//! Embeds JIRA and Confluence attachments as images in JFM bodies.
//!
//! JFM embeds an uploaded file as `![alt](){type=file id=<media-id> collection=…}`.
//! The `id` there is the file's Atlassian Media Services UUID, not the
//! attachment ID. JIRA's REST API only reveals it through the redirect that
//! `GET /rest/api/3/attachment/content/{id}` answers with
//! ([`AtlassianClient::get_attachment_media_ref`]), with an empty collection.
//! Confluence reports it as the attachment's `fileId`, with the collection
//! `contentId-<page id>`. [`AttachmentStore`] hides the difference.
//!
//! This module closes that gap in three places:
//!
//! - [`describe_uploaded`] / [`describe_confluence_upload`] add `media_id`,
//!   `collection`, and a ready-made `jfm` snippet to freshly uploaded
//!   attachments.
//! - [`embed_images_with`] (JIRA shorthand: [`embed_images`]) rewrites `![alt](attachment:<id-or-filename>)` in a JFM
//!   body into the media form before the body is converted to ADF.
//! - With [`EmbedOptions::upload_images`] it also uploads images
//!   referenced by a local path (`![alt](img/shot.png)`) and embeds them.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use serde::Serialize;

use crate::atlassian::attrs::{format_kv, parse_attrs, Attrs};
use crate::atlassian::client::AtlassianClient;
use crate::atlassian::confluence_api::ConfluenceApi;
use crate::atlassian::confluence_types::ConfluenceAttachment;
use crate::atlassian::jira_types::JiraAttachment;

/// URL scheme-like prefix that references an attachment of the target issue.
pub const ATTACHMENT_SCHEME: &str = "attachment:";

/// Maximum number of attachment filenames listed in an "unknown attachment" error.
const MAX_LISTED_FILENAMES: usize = 20;

/// Maximum length of a Media Services file ID accepted from a redirect.
const MAX_MEDIA_ID_LEN: usize = 64;

/// The Media Services reference behind a JIRA attachment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MediaRef {
    /// Media Services file UUID (the `id` of an ADF `media` node).
    pub media_id: String,
    /// Media Services collection. JIRA attachments use the empty string.
    pub collection: String,
}

/// Parses the `Location` header of the attachment-content redirect.
///
/// The header points at `https://api.media.atlassian.com/file/<media-id>/binary?…`;
/// the path segment after `file` is the media ID and the `collection` query
/// parameter (absent or empty for JIRA attachments) the collection.
///
/// Errors never echo the URL: its query string carries a short-lived access
/// token.
pub fn parse_media_location(location: &str) -> Result<MediaRef> {
    let url = url::Url::parse(location.trim())
        .map_err(|_| anyhow!("Redirect location is not an absolute URL"))?;
    let segments: Vec<&str> = url
        .path_segments()
        .map(Iterator::collect)
        .unwrap_or_default();
    let media_id = segments
        .iter()
        .position(|segment| *segment == "file")
        .and_then(|index| segments.get(index + 1))
        .filter(|segment| is_media_id(segment))
        .ok_or_else(|| anyhow!("Redirect location has no `/file/<media-id>/` path"))?;
    let collection = url
        .query_pairs()
        .find(|(name, _)| name == "collection")
        .map(|(_, value)| value.into_owned())
        .unwrap_or_default();
    Ok(MediaRef {
        media_id: (*media_id).to_string(),
        collection,
    })
}

/// Returns true when `segment` looks like a Media Services file ID (a UUID).
fn is_media_id(segment: &str) -> bool {
    !segment.is_empty()
        && segment.len() <= MAX_MEDIA_ID_LEN
        && segment.chars().all(|c| c.is_ascii_hexdigit() || c == '-')
}

/// Renders the JFM snippet that embeds `media` as an image.
///
/// e.g. `![shot.png](){type=file id=0f6c… collection=""}`
#[must_use]
pub fn jfm_media_snippet(alt: &str, media: &MediaRef) -> String {
    format!(
        "![{}](){}",
        sanitize_alt(alt),
        media_attr_block(media, None)
    )
}

/// Removes the brackets that would end the alt text of `![alt](…)` early.
fn sanitize_alt(alt: &str) -> String {
    alt.chars().filter(|c| !matches!(c, '[' | ']')).collect()
}

/// Renders the `{type=file id=… collection=…}` block, keeping any other
/// attributes of `extra` (e.g. `width`, `layout`) after the media triple.
fn media_attr_block(media: &MediaRef, extra: Option<&Attrs>) -> String {
    let mut parts = vec![
        "type=file".to_string(),
        format_kv("id", &media.media_id),
        format_collection(&media.collection),
    ];
    if let Some(extra) = extra {
        let keep = |key: &str| !matches!(key, "type" | "id" | "collection");
        for (key, value) in extra.map.iter().filter(|(key, _)| keep(key)) {
            parts.push(format_kv(key, value));
        }
        for key in extra.multi.keys().filter(|key| keep(key)) {
            for value in extra.get_all(key) {
                parts.push(format_kv(key, value));
            }
        }
        parts.extend(extra.flags.iter().cloned());
    }
    format!("{{{}}}", parts.join(" "))
}

/// Formats the `collection` attribute, spelling an empty one as `collection=""`.
#[must_use]
pub fn format_collection(collection: &str) -> String {
    if collection.is_empty() {
        "collection=\"\"".to_string()
    } else {
        format_kv("collection", collection)
    }
}

// ── Finding images in a JFM body ────────────────────────────────────

/// One `![alt](target){attrs}` occurrence in a JFM body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ImageRef<'a> {
    /// Byte offset of the leading `!`.
    pub start: usize,
    /// Byte offset just past the image, including a trailing `{…}` block.
    pub end: usize,
    /// Alt text between the brackets.
    pub alt: &'a str,
    /// Raw target between the parentheses (angle brackets removed).
    pub target: &'a str,
    /// Attribute block directly after the image, if any.
    pub attrs: Option<Attrs>,
}

/// What an image target points at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageTarget<'a> {
    /// `attachment:<id-or-filename>` — an attachment of the issue.
    Attachment(&'a str),
    /// A local filesystem path (no URL scheme).
    LocalPath(&'a str),
    /// A URL, an anchor, or an already-embedded `()` media node.
    Other,
}

/// Classifies an image target.
pub(crate) fn classify_target(target: &str) -> ImageTarget<'_> {
    let target = target.trim();
    if let Some(spec) = target.strip_prefix(ATTACHMENT_SCHEME) {
        return ImageTarget::Attachment(spec.trim());
    }
    if target.is_empty() || target.starts_with('#') || has_url_scheme(target) {
        return ImageTarget::Other;
    }
    ImageTarget::LocalPath(target)
}

/// Returns true when `target` starts with a URL scheme such as `https:` or
/// `data:`. A single letter before the colon is a Windows drive (`C:\…`).
fn has_url_scheme(target: &str) -> bool {
    let Some(colon) = target.find(':') else {
        return false;
    };
    let scheme = &target[..colon];
    scheme.len() > 1
        && scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        && scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
}

/// Finds every image in `markdown`, skipping fenced code blocks and inline
/// code spans.
pub(crate) fn find_image_refs(markdown: &str) -> Vec<ImageRef<'_>> {
    let mut refs = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    let mut offset = 0;
    for line in markdown.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if let Some((marker, len)) = fence_marker(trimmed) {
            match fence {
                None => fence = Some((marker, len)),
                Some((open, open_len))
                    if marker == open && len >= open_len && trimmed[len..].trim().is_empty() =>
                {
                    fence = None;
                }
                Some(_) => {}
            }
        } else if fence.is_none() {
            scan_line(line, offset, &mut refs);
        }
        offset += line.len();
    }
    refs
}

/// Returns the fence character and run length when `line` opens or closes a
/// fenced code block (three or more backticks or tildes).
fn fence_marker(line: &str) -> Option<(char, usize)> {
    let marker = line.chars().next().filter(|c| matches!(c, '`' | '~'))?;
    let len = line.chars().take_while(|c| *c == marker).count();
    (len >= 3).then_some((marker, len))
}

/// Collects the images on one line (outside code spans).
fn scan_line<'a>(line: &'a str, offset: usize, refs: &mut Vec<ImageRef<'a>>) {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'`' => i = skip_code_span(line, i),
            b'!' if bytes.get(i + 1) == Some(&b'[') => {
                if let Some(image) = parse_image_at(line, i) {
                    i = image.end;
                    refs.push(ImageRef {
                        start: offset + image.start,
                        end: offset + image.end,
                        ..image
                    });
                } else {
                    i += 2;
                }
            }
            _ => i += 1,
        }
    }
}

/// Returns the index just past the code span opening at `start`, or past the
/// backtick run when it is never closed on this line.
fn skip_code_span(line: &str, start: usize) -> usize {
    let run = line[start..].chars().take_while(|c| *c == '`').count();
    let delimiter = &line[start..start + run];
    let after = start + run;
    line[after..]
        .find(delimiter)
        .map_or(after, |pos| after + pos + run)
}

/// Parses `![alt](target){attrs}` starting at `start` (the `!`). Offsets in the
/// result are relative to `line`.
fn parse_image_at(line: &str, start: usize) -> Option<ImageRef<'_>> {
    let alt_start = start + 2;
    let alt_len = line[alt_start..].find("](")?;
    let alt = &line[alt_start..alt_start + alt_len];
    if alt.contains('\n') {
        return None;
    }
    let paren_open = alt_start + alt_len + 1;
    let paren_close = find_closing_paren(line, paren_open)?;
    let raw_target = line[paren_open + 1..paren_close].trim();
    let target = raw_target
        .strip_prefix('<')
        .and_then(|t| t.strip_suffix('>'))
        .unwrap_or(raw_target);
    let mut end = paren_close + 1;
    let mut attrs = None;
    if line[end..].starts_with('{') {
        if let Some((attrs_end, parsed)) = parse_attrs(line, end) {
            end = attrs_end;
            attrs = Some(parsed);
        }
    }
    Some(ImageRef {
        start,
        end,
        alt,
        target,
        attrs,
    })
}

/// Finds the `)` matching the `(` at `open`, honouring nested parentheses.
fn find_closing_paren(line: &str, open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (index, c) in line[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + index);
                }
            }
            '\n' => return None,
            _ => {}
        }
    }
    None
}

/// Returns true when `markdown` contains an image [`embed_images`] would
/// rewrite: an `attachment:` reference, or (with `upload_images`) a local path.
///
/// Lets callers skip the attachment lookup (and credentials) for bodies that
/// have nothing to embed.
#[must_use]
pub fn has_embeddable_images(markdown: &str, upload_images: bool) -> bool {
    find_image_refs(markdown)
        .iter()
        .any(|image| match classify_target(image.target) {
            ImageTarget::Attachment(_) => true,
            ImageTarget::LocalPath(_) => upload_images,
            ImageTarget::Other => false,
        })
}

// ── Attachment stores ───────────────────────────────────────────────

/// An attachment an image can embed, from either JIRA or Confluence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedAttachment {
    /// Attachment ID (JIRA `246725`, Confluence `att12345`).
    pub id: String,
    /// File name (Confluence: the attachment title).
    pub filename: String,
    /// File size in bytes, when known.
    pub size: Option<u64>,
    /// Media reference, when the listing already carries it (Confluence).
    pub media: Option<MediaRef>,
}

impl From<JiraAttachment> for EmbedAttachment {
    fn from(attachment: JiraAttachment) -> Self {
        Self {
            id: attachment.id,
            filename: attachment.filename,
            size: Some(attachment.size),
            media: None,
        }
    }
}

/// Where the attachments of the written content live: a JIRA issue or a
/// Confluence page.
#[async_trait]
pub trait AttachmentStore: Send + Sync {
    /// Names the container in messages, e.g. `PROJ-123` or `page 12345`.
    fn container(&self) -> String;
    /// Lists every attachment of the container.
    async fn list(&self) -> Result<Vec<EmbedAttachment>>;
    /// Uploads `files` as new attachments, returned in the order of `files`.
    async fn upload(&self, files: &[PathBuf]) -> Result<Vec<EmbedAttachment>>;
    /// Resolves the media reference that embeds `attachment`.
    async fn media_ref(&self, attachment: &EmbedAttachment) -> Result<MediaRef>;
}

/// The attachments of a JIRA issue.
///
/// The media ID comes from the attachment-content redirect
/// ([`AtlassianClient::get_attachment_media_ref`]); the collection is empty.
pub struct JiraAttachmentStore<'a> {
    client: &'a AtlassianClient,
    issue_key: &'a str,
}

impl<'a> JiraAttachmentStore<'a> {
    /// Creates a store for the attachments of `issue_key`.
    #[must_use]
    pub fn new(client: &'a AtlassianClient, issue_key: &'a str) -> Self {
        Self { client, issue_key }
    }
}

#[async_trait]
impl AttachmentStore for JiraAttachmentStore<'_> {
    fn container(&self) -> String {
        self.issue_key.to_string()
    }

    async fn list(&self) -> Result<Vec<EmbedAttachment>> {
        let attachments = self.client.get_attachments(self.issue_key).await?;
        Ok(attachments.into_iter().map(EmbedAttachment::from).collect())
    }

    async fn upload(&self, files: &[PathBuf]) -> Result<Vec<EmbedAttachment>> {
        let created = self
            .client
            .upload_attachments(self.issue_key, files)
            .await?;
        Ok(created.into_iter().map(EmbedAttachment::from).collect())
    }

    async fn media_ref(&self, attachment: &EmbedAttachment) -> Result<MediaRef> {
        self.client.get_attachment_media_ref(&attachment.id).await
    }
}

/// Page size used to drain a Confluence page's attachment listing.
const CONFLUENCE_ATTACHMENT_PAGE_SIZE: u32 = 250;

/// The attachments of a Confluence page.
///
/// Confluence reports the media ID as the attachment's `fileId`; the
/// collection is `contentId-<page id>`.
pub struct ConfluenceAttachmentStore<'a> {
    api: &'a ConfluenceApi,
    page_id: &'a str,
}

impl<'a> ConfluenceAttachmentStore<'a> {
    /// Creates a store for the attachments of page `page_id`.
    #[must_use]
    pub fn new(api: &'a ConfluenceApi, page_id: &'a str) -> Self {
        Self { api, page_id }
    }
}

/// Returns the media collection of the attachments of Confluence page `page_id`.
#[must_use]
pub fn confluence_collection(page_id: &str) -> String {
    format!("contentId-{page_id}")
}

/// Converts a Confluence attachment, deriving its media reference from `fileId`.
fn confluence_embed_attachment(attachment: ConfluenceAttachment, page_id: &str) -> EmbedAttachment {
    EmbedAttachment {
        media: attachment.file_id.map(|media_id| MediaRef {
            media_id,
            collection: confluence_collection(page_id),
        }),
        id: attachment.id,
        filename: attachment.title,
        size: attachment.file_size,
    }
}

#[async_trait]
impl AttachmentStore for ConfluenceAttachmentStore<'_> {
    fn container(&self) -> String {
        format!("page {}", self.page_id)
    }

    async fn list(&self) -> Result<Vec<EmbedAttachment>> {
        let mut all = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let page = self
                .api
                .list_attachments(
                    self.page_id,
                    cursor.as_deref(),
                    CONFLUENCE_ATTACHMENT_PAGE_SIZE,
                )
                .await?;
            all.extend(
                page.results
                    .into_iter()
                    .map(|a| confluence_embed_attachment(a, self.page_id)),
            );
            match page.next_cursor {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        Ok(all)
    }

    async fn upload(&self, files: &[PathBuf]) -> Result<Vec<EmbedAttachment>> {
        let mut created = Vec::with_capacity(files.len());
        for file in files {
            let attachment = self
                .api
                .upload_attachment(self.page_id, file, None, None, true)
                .await
                .with_context(|| {
                    format!(
                        "Failed to upload {} to page {} (Confluence refuses a second \
                         attachment with the same name: rename the file or reference the \
                         existing one with `attachment:`)",
                        file.display(),
                        self.page_id
                    )
                })?;
            created.push(confluence_embed_attachment(attachment, self.page_id));
        }
        Ok(created)
    }

    async fn media_ref(&self, attachment: &EmbedAttachment) -> Result<MediaRef> {
        if let Some(media) = &attachment.media {
            return Ok(media.clone());
        }
        let fetched = self.api.get_attachment(&attachment.id).await?;
        let page_id = fetched.page_id.clone();
        let page_id = page_id.as_deref().unwrap_or(self.page_id);
        confluence_embed_attachment(fetched, page_id)
            .media
            .ok_or_else(|| {
                anyhow!(
                    "Confluence reports no file ID for attachment {}",
                    attachment.id
                )
            })
    }
}

// ── Resolving attachments ───────────────────────────────────────────

/// Picks the attachment `spec` names: an attachment ID, else an exact filename.
///
/// Several attachments with the same filename resolve to the newest (highest
/// ID — JIRA assigns attachment IDs in ascending order) and return a warning.
/// Confluence allows one attachment per filename on a page, so a Confluence
/// filename never matches twice.
pub(crate) fn resolve_attachment<'a>(
    attachments: &'a [EmbedAttachment],
    container: &str,
    spec: &str,
) -> Result<(&'a EmbedAttachment, Option<String>)> {
    if spec.is_empty() {
        bail!(
            "`{ATTACHMENT_SCHEME}` needs an attachment ID or filename, e.g. `attachment:shot.png`"
        );
    }
    if let Some(attachment) = attachments.iter().find(|a| a.id == spec) {
        return Ok((attachment, None));
    }
    let matches: Vec<&EmbedAttachment> =
        attachments.iter().filter(|a| a.filename == spec).collect();
    match matches.as_slice() {
        [] => Err(unknown_attachment_error(attachments, container, spec)),
        [only] => Ok((only, None)),
        several => {
            let newest = newest_attachment(several.iter().copied())
                .ok_or_else(|| anyhow!("No attachment matches `{spec}`"))?;
            let warning = format!(
                "`{ATTACHMENT_SCHEME}{spec}` matches {} attachments on {container}; \
                 embedding the newest (id {})",
                several.len(),
                newest.id
            );
            Ok((newest, Some(warning)))
        }
    }
}

/// Returns the attachment with the highest ID, comparing the digits of the ID
/// numerically (`10010` beats `9999`). Only JIRA IDs are ordered by age;
/// Confluence never offers two candidates (see [`resolve_attachment`]).
fn newest_attachment<'a>(
    attachments: impl Iterator<Item = &'a EmbedAttachment>,
) -> Option<&'a EmbedAttachment> {
    attachments.max_by_key(|a| {
        let digits: String = a.id.chars().filter(char::is_ascii_digit).collect();
        (digits.parse::<u64>().unwrap_or(0), a.id.clone())
    })
}

/// Builds the error for an `attachment:` reference nothing matches.
fn unknown_attachment_error(
    attachments: &[EmbedAttachment],
    container: &str,
    spec: &str,
) -> anyhow::Error {
    if attachments.is_empty() {
        return anyhow!(
            "Unknown attachment `{ATTACHMENT_SCHEME}{spec}`: {container} has no attachments \
             (upload the file first, or pass `upload_images` with a local path)"
        );
    }
    let mut names: Vec<&str> = attachments.iter().map(|a| a.filename.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    let more = names.len().saturating_sub(MAX_LISTED_FILENAMES);
    names.truncate(MAX_LISTED_FILENAMES);
    let suffix = if more > 0 {
        format!(", … and {more} more")
    } else {
        String::new()
    };
    anyhow!(
        "Unknown attachment `{ATTACHMENT_SCHEME}{spec}`: no attachment of {container} has that \
         ID or filename. Attachments: {}{suffix}",
        names.join(", ")
    )
}

// ── Upload results ──────────────────────────────────────────────────

/// An uploaded attachment plus what it takes to embed it in JFM.
#[derive(Debug, Clone, Serialize)]
pub struct EmbeddableAttachment<T> {
    /// The attachment as the API returned it.
    #[serde(flatten)]
    pub attachment: T,
    /// Media Services file UUID, or `None` when it could not be resolved.
    pub media_id: Option<String>,
    /// Media Services collection (empty for JIRA attachments,
    /// `contentId-<page id>` for Confluence), or `None` when the media ID
    /// could not be resolved.
    pub collection: Option<String>,
    /// Ready-to-paste JFM image, e.g. `![shot.png](){type=file id=… collection=""}`.
    pub jfm: Option<String>,
}

impl<T> EmbeddableAttachment<T> {
    /// Pairs `attachment` with the outcome of its media lookup, pushing a
    /// warning when the lookup failed.
    fn new(
        attachment: T,
        id: &str,
        filename: &str,
        media: Result<MediaRef>,
        warnings: &mut Vec<String>,
    ) -> Self {
        match media {
            Ok(media) => Self {
                jfm: Some(jfm_media_snippet(filename, &media)),
                media_id: Some(media.media_id),
                collection: Some(media.collection),
                attachment,
            },
            Err(err) => {
                warnings.push(format!(
                    "Could not resolve the media ID of attachment {id} ({filename}): {err:#}. \
                     The upload succeeded; embed it later with `![alt]({ATTACHMENT_SCHEME}{id})`."
                ));
                Self {
                    attachment,
                    media_id: None,
                    collection: None,
                    jfm: None,
                }
            }
        }
    }
}

/// Resolves the media reference of each uploaded JIRA attachment.
///
/// A failed lookup does not fail the upload: that attachment gets
/// `media_id: None` and a warning naming the `attachment:` fallback.
pub async fn describe_uploaded(
    client: &AtlassianClient,
    attachments: Vec<JiraAttachment>,
) -> (Vec<EmbeddableAttachment<JiraAttachment>>, Vec<String>) {
    let mut described = Vec::with_capacity(attachments.len());
    let mut warnings = Vec::new();
    for attachment in attachments {
        let media = client.get_attachment_media_ref(&attachment.id).await;
        let id = attachment.id.clone();
        let filename = attachment.filename.clone();
        described.push(EmbeddableAttachment::new(
            attachment,
            &id,
            &filename,
            media,
            &mut warnings,
        ));
    }
    (described, warnings)
}

/// Adds the media reference to an uploaded Confluence attachment.
///
/// Uses the upload response's `fileId`, fetching the attachment once more when
/// the response lacks it. A failed lookup only warns.
pub async fn describe_confluence_upload(
    api: &ConfluenceApi,
    page_id: &str,
    attachment: ConfluenceAttachment,
) -> (EmbeddableAttachment<ConfluenceAttachment>, Vec<String>) {
    let store = ConfluenceAttachmentStore::new(api, page_id);
    let embed = confluence_embed_attachment(attachment.clone(), page_id);
    let media = store.media_ref(&embed).await;
    let mut warnings = Vec::new();
    let described =
        EmbeddableAttachment::new(attachment, &embed.id, &embed.filename, media, &mut warnings);
    (described, warnings)
}

// ── Rewriting a JFM body ────────────────────────────────────────────

/// Options for [`embed_images`].
#[derive(Debug, Clone, Copy, Default)]
pub struct EmbedOptions<'a> {
    /// Upload images referenced by a local path and embed them. Off by
    /// default: an upload writes to the issue or page.
    pub upload_images: bool,
    /// Directory relative local paths resolve against — the directory of the
    /// body file. `None` accepts only absolute paths.
    pub base_dir: Option<&'a Path>,
    /// Resolve references without uploading anything; local images stay as
    /// they are and are listed in a warning.
    pub dry_run: bool,
}

/// Result of [`embed_images`].
#[derive(Debug, Clone, Default)]
pub struct EmbedOutcome {
    /// The body with every resolvable image rewritten to the media form.
    pub markdown: String,
    /// Non-fatal notes (ambiguous filenames, skipped uploads).
    pub warnings: Vec<String>,
    /// Attachments uploaded for local images.
    pub uploaded: Vec<EmbedAttachment>,
}

/// Rewrites `attachment:` references (and, with
/// [`EmbedOptions::upload_images`], local image paths) in a JFM body bound for
/// JIRA issue `issue_key`. See [`embed_images_with`].
pub async fn embed_images(
    client: &AtlassianClient,
    issue_key: &str,
    markdown: &str,
    options: EmbedOptions<'_>,
) -> Result<EmbedOutcome> {
    embed_images_with(
        &JiraAttachmentStore::new(client, issue_key),
        markdown,
        options,
    )
    .await
}

/// Rewrites `attachment:` references (and, with
/// [`EmbedOptions::upload_images`], local image paths) in a JFM body into
/// embedded media nodes, using the attachments of `store`.
///
/// Every `attachment:` reference and local path is checked before anything is
/// uploaded, so a bad one fails the call without writing. Local images whose
/// filename and size match an existing attachment reuse it instead of
/// uploading a duplicate. Returns the body unchanged, without any API call,
/// when nothing needs embedding.
pub async fn embed_images_with(
    store: &dyn AttachmentStore,
    markdown: &str,
    options: EmbedOptions<'_>,
) -> Result<EmbedOutcome> {
    let images = find_image_refs(markdown);
    let wanted = |image: &ImageRef<'_>| match classify_target(image.target) {
        ImageTarget::Attachment(_) => true,
        ImageTarget::LocalPath(_) => options.upload_images,
        ImageTarget::Other => false,
    };
    if !images.iter().any(wanted) {
        return Ok(EmbedOutcome {
            markdown: markdown.to_string(),
            ..EmbedOutcome::default()
        });
    }

    let container = store.container();
    let attachments = store.list().await?;
    let mut warnings = Vec::new();

    // Resolve `attachment:` references first so a bad one fails before any upload.
    let mut resolved: HashMap<usize, EmbedAttachment> = HashMap::new();
    for (index, image) in images.iter().enumerate() {
        if let ImageTarget::Attachment(spec) = classify_target(image.target) {
            let (attachment, warning) = resolve_attachment(&attachments, &container, spec)?;
            resolved.insert(index, attachment.clone());
            warnings.extend(warning);
        }
    }

    let mut uploaded = Vec::new();
    if options.upload_images {
        let local = upload_local_images(
            store,
            &container,
            &images,
            &attachments,
            options,
            &mut warnings,
        )
        .await?;
        for (index, attachment) in local {
            let is_new = !attachments.iter().any(|a| a.id == attachment.id)
                && !uploaded
                    .iter()
                    .any(|a: &EmbedAttachment| a.id == attachment.id);
            if is_new {
                uploaded.push(attachment.clone());
            }
            resolved.insert(index, attachment);
        }
    }

    let mut media_refs: HashMap<String, MediaRef> = HashMap::new();
    let mut rewritten = String::with_capacity(markdown.len());
    let mut copied_to = 0;
    for (index, image) in images.iter().enumerate() {
        let Some(attachment) = resolved.get(&index) else {
            continue;
        };
        let media = if let Some(media) = media_refs.get(&attachment.id) {
            media.clone()
        } else {
            let media = store.media_ref(attachment).await.with_context(|| {
                format!(
                    "Failed to resolve the media ID of attachment {} for image `{}`",
                    attachment.id, image.target
                )
            })?;
            media_refs.insert(attachment.id.clone(), media.clone());
            media
        };
        rewritten.push_str(&markdown[copied_to..image.start]);
        rewritten.push_str(&format!("![{}]()", image.alt));
        rewritten.push_str(&media_attr_block(&media, image.attrs.as_ref()));
        copied_to = image.end;
    }
    rewritten.push_str(&markdown[copied_to..]);

    Ok(EmbedOutcome {
        markdown: rewritten,
        warnings,
        uploaded,
    })
}

/// Embeds the images of a JFM body for a write tool or command.
///
/// `body_path` is the file the body was read from (relative image paths
/// resolve against its directory); `None` or `-` for an inline body or stdin.
/// Returns the body unchanged, without any API call, when nothing needs
/// embedding. The notes list uploads and non-fatal warnings for the caller to
/// show.
pub async fn embed_body(
    store: &dyn AttachmentStore,
    body: String,
    body_path: Option<&str>,
    upload_images: bool,
    dry_run: bool,
) -> Result<(String, Vec<String>)> {
    if !has_embeddable_images(&body, upload_images) {
        return Ok((body, Vec::new()));
    }
    let base_dir = body_base_dir(body_path);
    let outcome = embed_images_with(
        store,
        &body,
        EmbedOptions {
            upload_images,
            base_dir: base_dir.as_deref(),
            dry_run,
        },
    )
    .await?;
    let mut notes = Vec::with_capacity(outcome.warnings.len() + 1);
    if !outcome.uploaded.is_empty() {
        let names: Vec<String> = outcome
            .uploaded
            .iter()
            .map(|a| format!("{} (id {})", a.filename, a.id))
            .collect();
        notes.push(format!(
            "Uploaded {} image(s) to {}: {}",
            names.len(),
            store.container(),
            names.join(", ")
        ));
    }
    notes.extend(outcome.warnings);
    Ok((outcome.markdown, notes))
}

/// A local image file referenced by the body.
struct LocalImage {
    path: PathBuf,
    filename: String,
    size: u64,
}

/// Uploads (or reuses) the local images of `images`, returning the attachment
/// each image index resolves to. In a dry run nothing is uploaded and the
/// images that would be are listed in a warning.
async fn upload_local_images(
    store: &dyn AttachmentStore,
    container: &str,
    images: &[ImageRef<'_>],
    attachments: &[EmbedAttachment],
    options: EmbedOptions<'_>,
    warnings: &mut Vec<String>,
) -> Result<Vec<(usize, EmbedAttachment)>> {
    let mut resolved = Vec::new();
    let mut by_path: HashMap<PathBuf, EmbedAttachment> = HashMap::new();
    let mut pending: Vec<(usize, LocalImage)> = Vec::new();

    for (index, image) in images.iter().enumerate() {
        let ImageTarget::LocalPath(raw) = classify_target(image.target) else {
            continue;
        };
        let local = local_image(raw, options.base_dir)?;
        if let Some(existing) = by_path.get(&local.path) {
            resolved.push((index, existing.clone()));
            continue;
        }
        let reusable = newest_attachment(
            attachments
                .iter()
                .filter(|a| a.filename == local.filename && a.size == Some(local.size)),
        );
        if let Some(existing) = reusable {
            by_path.insert(local.path.clone(), existing.clone());
            resolved.push((index, existing.clone()));
        } else {
            pending.push((index, local));
        }
    }

    // Upload each distinct file once; later references reuse the first upload.
    let mut files: Vec<PathBuf> = Vec::new();
    for (_, local) in &pending {
        if !files.contains(&local.path) {
            files.push(local.path.clone());
        }
    }
    if files.is_empty() {
        return Ok(resolved);
    }
    if options.dry_run {
        let names: Vec<String> = files.iter().map(|p| p.display().to_string()).collect();
        warnings.push(format!(
            "Dry run: would upload {} local image(s) to {container}: {}",
            names.len(),
            names.join(", ")
        ));
        return Ok(resolved);
    }

    let created = store.upload(&files).await?;
    if created.len() != files.len() {
        bail!(
            "Got {} attachment(s) back for {} uploaded image(s) on {container}",
            created.len(),
            files.len()
        );
    }
    for (path, attachment) in files.into_iter().zip(created) {
        by_path.insert(path, attachment);
    }
    for (index, local) in pending {
        let attachment = by_path
            .get(&local.path)
            .ok_or_else(|| anyhow!("Uploaded image {} is missing", local.path.display()))?;
        resolved.push((index, attachment.clone()));
    }
    Ok(resolved)
}

/// Resolves a local image path against `base_dir` and reads its metadata.
fn local_image(raw: &str, base_dir: Option<&Path>) -> Result<LocalImage> {
    let raw_path = Path::new(raw);
    let path = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else if let Some(base) = base_dir {
        base.join(raw_path)
    } else {
        bail!(
            "Cannot resolve relative image path `{raw}`: pass the body as a file \
             (`body_path`/`content_path`) so it resolves against the file's directory, \
             or use an absolute path"
        );
    };
    let metadata = std::fs::metadata(&path)
        .with_context(|| format!("Failed to read image file {}", path.display()))?;
    if !metadata.is_file() {
        bail!("Image path {} is not a file", path.display());
    }
    let filename = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .ok_or_else(|| anyhow!("Image path {} has no filename", path.display()))?;
    Ok(LocalImage {
        path,
        filename,
        size: metadata.len(),
    })
}

/// Returns the directory relative image paths of a body file resolve against.
///
/// `None` for stdin (`-`) or an inline body.
#[must_use]
pub fn body_base_dir(body_path: Option<&str>) -> Option<PathBuf> {
    let path = body_path.filter(|p| !p.is_empty() && *p != "-")?;
    let parent = Path::new(path).parent()?;
    Some(if parent.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        parent.to_path_buf()
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::atlassian::convert::{adf_to_markdown, markdown_to_adf};

    const MEDIA_ID: &str = "3f1c9a2e-5b7d-4e8f-9a0b-1c2d3e4f5a6b";

    fn attachment(id: &str, filename: &str, size: u64) -> JiraAttachment {
        JiraAttachment {
            id: id.to_string(),
            filename: filename.to_string(),
            mime_type: "image/png".to_string(),
            size,
            content_url: format!("https://org.atlassian.net/attachment/content/{id}"),
        }
    }

    fn embed(id: &str, filename: &str) -> EmbedAttachment {
        EmbedAttachment {
            id: id.to_string(),
            filename: filename.to_string(),
            size: Some(1),
            media: None,
        }
    }

    fn media_location(media_id: &str) -> String {
        format!(
            "https://api.media.atlassian.com/file/{media_id}/binary?token=SECRET-TOKEN&client=abc&collection=&max-age=2592000"
        )
    }

    fn client(server: &MockServer) -> AtlassianClient {
        AtlassianClient::new(&server.uri(), "user@test.com", "token").unwrap()
    }

    async fn mount_attachments(server: &MockServer, attachments: serde_json::Value) {
        Mock::given(method("GET"))
            .and(path("/rest/api/3/issue/PROJ-1"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"fields": {"attachment": attachments}})),
            )
            .mount(server)
            .await;
    }

    async fn mount_media_redirect(server: &MockServer, attachment_id: &str, media_id: &str) {
        Mock::given(method("GET"))
            .and(path(format!(
                "/rest/api/3/attachment/content/{attachment_id}"
            )))
            .respond_with(
                ResponseTemplate::new(303).insert_header("Location", media_location(media_id)),
            )
            .mount(server)
            .await;
    }

    // ── parse_media_location ────────────────────────────────────────

    #[test]
    fn parse_media_location_with_empty_collection() {
        let media = parse_media_location(&media_location(MEDIA_ID)).unwrap();
        assert_eq!(media.media_id, MEDIA_ID);
        assert_eq!(media.collection, "");
    }

    #[test]
    fn parse_media_location_with_collection() {
        let media = parse_media_location(&format!(
            "https://api.media.atlassian.com/file/{MEDIA_ID}/binary?collection=contentId-123&token=x"
        ))
        .unwrap();
        assert_eq!(media.media_id, MEDIA_ID);
        assert_eq!(media.collection, "contentId-123");
    }

    #[test]
    fn parse_media_location_without_collection() {
        let media = parse_media_location(&format!(
            "https://api.media.atlassian.com/file/{MEDIA_ID}/binary?token=x"
        ))
        .unwrap();
        assert_eq!(media.collection, "");
    }

    #[test]
    fn parse_media_location_rejects_relative_url() {
        let err = parse_media_location(&format!("/file/{MEDIA_ID}/binary")).unwrap_err();
        assert!(err.to_string().contains("not an absolute URL"));
    }

    #[test]
    fn parse_media_location_rejects_missing_file_segment() {
        let err = parse_media_location("https://api.media.atlassian.com/upload?token=SECRET-TOKEN")
            .unwrap_err();
        assert!(err.to_string().contains("/file/<media-id>/"));
    }

    #[test]
    fn parse_media_location_rejects_non_uuid_media_id() {
        let err = parse_media_location(
            "https://api.media.atlassian.com/file/not a uuid!/binary?token=SECRET-TOKEN",
        )
        .unwrap_err();
        assert!(err.to_string().contains("/file/<media-id>/"));
    }

    #[test]
    fn parse_media_location_errors_never_echo_the_token() {
        for bad in [
            "https://api.media.atlassian.com/nope?token=SECRET-TOKEN",
            "not a url token=SECRET-TOKEN",
        ] {
            let err = parse_media_location(bad).unwrap_err();
            assert!(!format!("{err:#}").contains("SECRET-TOKEN"));
        }
    }

    // ── snippets ────────────────────────────────────────────────────

    #[test]
    fn jfm_media_snippet_spells_empty_collection() {
        let media = MediaRef {
            media_id: MEDIA_ID.to_string(),
            collection: String::new(),
        };
        assert_eq!(
            jfm_media_snippet("dcs33220_01.png", &media),
            format!("![dcs33220_01.png](){{type=file id={MEDIA_ID} collection=\"\"}}")
        );
    }

    #[test]
    fn jfm_media_snippet_strips_brackets_from_alt() {
        let media = MediaRef {
            media_id: MEDIA_ID.to_string(),
            collection: "c".to_string(),
        };
        assert!(jfm_media_snippet("a[1].png", &media).starts_with("![a1.png]()"));
    }

    #[test]
    fn format_collection_quotes_only_when_needed() {
        assert_eq!(format_collection(""), "collection=\"\"");
        assert_eq!(format_collection("col-1"), "collection=col-1");
        assert_eq!(format_collection("my col"), "collection=\"my col\"");
    }

    // ── classify_target / find_image_refs ───────────────────────────

    #[test]
    fn classify_target_variants() {
        assert_eq!(
            classify_target("attachment:246725"),
            ImageTarget::Attachment("246725")
        );
        assert_eq!(
            classify_target("attachment: shot.png "),
            ImageTarget::Attachment("shot.png")
        );
        assert_eq!(
            classify_target("img/x.png"),
            ImageTarget::LocalPath("img/x.png")
        );
        assert_eq!(
            classify_target("C:\\shots\\x.png"),
            ImageTarget::LocalPath("C:\\shots\\x.png")
        );
        assert_eq!(classify_target("https://e.com/x.png"), ImageTarget::Other);
        assert_eq!(
            classify_target("data:image/png;base64,AA"),
            ImageTarget::Other
        );
        assert_eq!(classify_target("#anchor"), ImageTarget::Other);
        assert_eq!(classify_target(""), ImageTarget::Other);
    }

    #[test]
    fn find_image_refs_reads_alt_target_and_attrs() {
        let md = "Intro\n\n![Shot](attachment:a.png){width=400 layout=wide}\n";
        let refs = find_image_refs(md);
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].alt, "Shot");
        assert_eq!(refs[0].target, "attachment:a.png");
        assert_eq!(refs[0].attrs.as_ref().unwrap().get("width"), Some("400"));
        assert_eq!(
            &md[refs[0].start..refs[0].end],
            "![Shot](attachment:a.png){width=400 layout=wide}"
        );
    }

    #[test]
    fn find_image_refs_skips_code() {
        let md = "```\n![a](attachment:in-fence.png)\n```\n\
                  `![b](attachment:in-span.png)` and ![c](attachment:real.png)\n\
                  ~~~~md\n![d](attachment:tilde.png)\n~~~~\n";
        let targets: Vec<&str> = find_image_refs(md).iter().map(|r| r.target).collect();
        assert_eq!(targets, vec!["attachment:real.png"]);
    }

    #[test]
    fn find_image_refs_handles_angle_brackets_nested_parens_and_several_per_line() {
        let md = "![a](<my shot.png>) ![b](img/x (1).png) ![c]()\n";
        let targets: Vec<&str> = find_image_refs(md).iter().map(|r| r.target).collect();
        assert_eq!(targets, vec!["my shot.png", "img/x (1).png", ""]);
    }

    #[test]
    fn has_embeddable_images_respects_upload_flag() {
        assert!(has_embeddable_images("![a](attachment:1)", false));
        assert!(!has_embeddable_images("![a](img/x.png)", false));
        assert!(has_embeddable_images("![a](img/x.png)", true));
        assert!(!has_embeddable_images("![a](https://e.com/x.png)", true));
        assert!(!has_embeddable_images(
            "![a](){type=file id=x collection=\"\"}",
            true
        ));
    }

    // ── resolve_attachment ──────────────────────────────────────────

    #[test]
    fn resolve_attachment_by_id() {
        let list = vec![embed("246725", "a.png"), embed("2", "b.png")];
        let (found, warning) = resolve_attachment(&list, "PROJ-1", "246725").unwrap();
        assert_eq!(found.filename, "a.png");
        assert!(warning.is_none());
    }

    #[test]
    fn resolve_attachment_by_filename() {
        let list = vec![embed("1", "a.png"), embed("2", "b.png")];
        let (found, warning) = resolve_attachment(&list, "PROJ-1", "b.png").unwrap();
        assert_eq!(found.id, "2");
        assert!(warning.is_none());
    }

    #[test]
    fn resolve_attachment_ambiguous_filename_takes_newest_with_warning() {
        let list = vec![
            embed("9", "a.png"),
            embed("100", "a.png"),
            embed("12", "a.png"),
        ];
        let (found, warning) = resolve_attachment(&list, "PROJ-1", "a.png").unwrap();
        assert_eq!(found.id, "100");
        let warning = warning.unwrap();
        assert!(warning.contains("matches 3 attachments"));
        assert!(warning.contains("id 100"));
    }

    #[test]
    fn resolve_attachment_unknown_lists_available_files() {
        let list = vec![embed("1", "a.png"), embed("2", "b.png")];
        let err = resolve_attachment(&list, "PROJ-1", "c.png").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Unknown attachment `attachment:c.png`"));
        assert!(msg.contains("a.png, b.png"));
    }

    #[test]
    fn resolve_attachment_unknown_on_issue_without_attachments() {
        let err = resolve_attachment(&[], "PROJ-1", "c.png").unwrap_err();
        assert!(err.to_string().contains("PROJ-1 has no attachments"));
    }

    #[test]
    fn resolve_attachment_rejects_empty_spec() {
        let err = resolve_attachment(&[embed("1", "a.png")], "PROJ-1", "").unwrap_err();
        assert!(err
            .to_string()
            .contains("needs an attachment ID or filename"));
    }

    // ── body_base_dir ───────────────────────────────────────────────

    #[test]
    fn body_base_dir_variants() {
        assert_eq!(body_base_dir(None), None);
        assert_eq!(body_base_dir(Some("-")), None);
        assert_eq!(body_base_dir(Some("body.md")), Some(PathBuf::from(".")));
        assert_eq!(
            body_base_dir(Some("notes/body.md")),
            Some(PathBuf::from("notes"))
        );
    }

    // ── round-trip ──────────────────────────────────────────────────

    #[test]
    fn media_with_empty_collection_round_trips() {
        let jfm = format!("![shot.png](){{type=file id={MEDIA_ID} collection=\"\"}}\n");
        let adf = markdown_to_adf(&jfm).unwrap();
        let media = &adf.content[0].content.as_ref().unwrap()[0];
        assert_eq!(media.attrs.as_ref().unwrap()["collection"], "");
        assert_eq!(media.attrs.as_ref().unwrap()["id"], MEDIA_ID);

        let back = adf_to_markdown(&adf).unwrap();
        assert!(
            back.contains(&format!("id={MEDIA_ID} collection=\"\"")),
            "collection must be spelled collection=\"\", got: {back}"
        );
        let again = markdown_to_adf(&back).unwrap();
        assert_eq!(again, adf);
    }

    #[test]
    fn media_with_legacy_bare_empty_collection_still_parses() {
        // Bodies read back before collection="" was emitted spell it `collection=`.
        let jfm = format!("![shot.png](){{type=file id={MEDIA_ID} collection=}}\n");
        let adf = markdown_to_adf(&jfm).unwrap();
        let media = &adf.content[0].content.as_ref().unwrap()[0];
        assert_eq!(media.attrs.as_ref().unwrap()["collection"], "");
        assert_eq!(media.attrs.as_ref().unwrap()["id"], MEDIA_ID);
    }

    // ── AtlassianClient::get_attachment_media_ref ───────────────────

    #[tokio::test]
    async fn get_attachment_media_ref_reads_location_without_following() {
        let server = MockServer::start().await;
        let location = format!("{}/file/{MEDIA_ID}/binary?token=SECRET-TOKEN", server.uri());
        Mock::given(method("GET"))
            .and(path("/rest/api/3/attachment/content/246725"))
            .and(header(
                "Authorization",
                "Basic dXNlckB0ZXN0LmNvbTp0b2tlbg==",
            ))
            .respond_with(ResponseTemplate::new(302).insert_header("Location", location))
            .expect(1)
            .mount(&server)
            .await;
        // Following the redirect would hit this mock: it must not be called.
        Mock::given(method("GET"))
            .and(path(format!("/file/{MEDIA_ID}/binary")))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(vec![0u8; 4]))
            .expect(0)
            .mount(&server)
            .await;

        let media = client(&server)
            .get_attachment_media_ref("246725")
            .await
            .unwrap();
        assert_eq!(media.media_id, MEDIA_ID);
        assert_eq!(media.collection, "");
    }

    #[tokio::test]
    async fn get_attachment_media_ref_direct_content_errors() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/rest/api/3/attachment/content/1"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(vec![1u8, 2, 3]))
            .mount(&server)
            .await;
        let err = client(&server)
            .get_attachment_media_ref("1")
            .await
            .unwrap_err();
        assert!(err.to_string().contains("served directly"));
    }

    #[tokio::test]
    async fn get_attachment_media_ref_api_error() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/rest/api/3/attachment/content/404404"))
            .respond_with(ResponseTemplate::new(404).set_body_string("Not Found"))
            .mount(&server)
            .await;
        let err = client(&server)
            .get_attachment_media_ref("404404")
            .await
            .unwrap_err();
        assert!(err.to_string().contains("404"));
    }

    #[tokio::test]
    async fn get_attachment_media_ref_without_location_errors() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/rest/api/3/attachment/content/1"))
            .respond_with(ResponseTemplate::new(302))
            .mount(&server)
            .await;
        let err = client(&server)
            .get_attachment_media_ref("1")
            .await
            .unwrap_err();
        assert!(err.to_string().contains("no Location header"));
    }

    #[tokio::test]
    async fn get_attachment_media_ref_bad_location_hides_token() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/rest/api/3/attachment/content/1"))
            .respond_with(ResponseTemplate::new(302).insert_header(
                "Location",
                "https://api.media.atlassian.com/elsewhere?token=SECRET-TOKEN",
            ))
            .mount(&server)
            .await;
        let err = client(&server)
            .get_attachment_media_ref("1")
            .await
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("Failed to read the media ID of attachment 1"));
        assert!(!msg.contains("SECRET-TOKEN"));
    }

    // ── describe_uploaded ───────────────────────────────────────────

    #[tokio::test]
    async fn describe_uploaded_adds_media_fields() {
        let server = MockServer::start().await;
        mount_media_redirect(&server, "10001", MEDIA_ID).await;
        let (described, warnings) =
            describe_uploaded(&client(&server), vec![attachment("10001", "shot.png", 4)]).await;
        assert!(warnings.is_empty());
        assert_eq!(described[0].media_id.as_deref(), Some(MEDIA_ID));
        assert_eq!(described[0].collection.as_deref(), Some(""));
        assert_eq!(
            described[0].jfm.as_deref(),
            Some(format!("![shot.png](){{type=file id={MEDIA_ID} collection=\"\"}}").as_str())
        );
    }

    #[tokio::test]
    async fn describe_uploaded_failed_lookup_warns_instead_of_failing() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/rest/api/3/attachment/content/10001"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;
        let (described, warnings) =
            describe_uploaded(&client(&server), vec![attachment("10001", "shot.png", 4)]).await;
        assert_eq!(described.len(), 1);
        assert!(described[0].media_id.is_none());
        assert!(described[0].jfm.is_none());
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("attachment:10001"));
    }

    // ── embed_images ────────────────────────────────────────────────

    #[tokio::test]
    async fn embed_images_without_references_makes_no_call() {
        // An unreachable server proves no request is made.
        let client = AtlassianClient::new("http://127.0.0.1:1", "u@t.com", "t").unwrap();
        let md = "Plain ![x](https://e.com/x.png) text\n";
        let outcome = embed_images(&client, "PROJ-1", md, EmbedOptions::default())
            .await
            .unwrap();
        assert_eq!(outcome.markdown, md);
    }

    #[tokio::test]
    async fn embed_images_resolves_attachment_by_filename_and_id() {
        let server = MockServer::start().await;
        mount_attachments(
            &server,
            serde_json::json!([
                {"id": "246725", "filename": "dcs33220_01.png", "mimeType": "image/png", "size": 10, "content": "https://x/1"},
                {"id": "246726", "filename": "other.png", "mimeType": "image/png", "size": 10, "content": "https://x/2"}
            ]),
        )
        .await;
        mount_media_redirect(&server, "246725", MEDIA_ID).await;
        let other_media = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";
        mount_media_redirect(&server, "246726", other_media).await;

        let md = "Before\n\n![Step 1](attachment:dcs33220_01.png)\n\n![b](attachment:246726){width=300}\n\n```\n![c](attachment:ignored.png)\n```\n";
        let outcome = embed_images(&client(&server), "PROJ-1", md, EmbedOptions::default())
            .await
            .unwrap();
        assert_eq!(
            outcome.markdown,
            format!(
                "Before\n\n![Step 1](){{type=file id={MEDIA_ID} collection=\"\"}}\n\n\
                 ![b](){{type=file id={other_media} collection=\"\" width=300}}\n\n\
                 ```\n![c](attachment:ignored.png)\n```\n"
            )
        );
        assert!(outcome.warnings.is_empty());
        assert!(outcome.uploaded.is_empty());

        let adf = markdown_to_adf(&outcome.markdown).unwrap();
        let first = &adf.content[1].content.as_ref().unwrap()[0];
        assert_eq!(first.node_type, "media");
        assert_eq!(first.attrs.as_ref().unwrap()["id"], MEDIA_ID);
    }

    #[tokio::test]
    async fn embed_images_unknown_attachment_fails_before_any_upload() {
        let server = MockServer::start().await;
        mount_attachments(&server, serde_json::json!([])).await;
        Mock::given(method("POST"))
            .and(path("/rest/api/3/issue/PROJ-1/attachments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
            .expect(0)
            .mount(&server)
            .await;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("x.png"), b"png").unwrap();

        let md = "![a](attachment:missing.png)\n![b](x.png)\n";
        let err = embed_images(
            &client(&server),
            "PROJ-1",
            md,
            EmbedOptions {
                upload_images: true,
                base_dir: Some(dir.path()),
                dry_run: false,
            },
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("Unknown attachment"));
    }

    #[tokio::test]
    async fn embed_images_uploads_local_images_once() {
        let server = MockServer::start().await;
        mount_attachments(&server, serde_json::json!([])).await;
        Mock::given(method("POST"))
            .and(path("/rest/api/3/issue/PROJ-1/attachments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {"id": "300", "filename": "x.png", "mimeType": "image/png", "size": 3, "content": "https://x/300"}
            ])))
            .expect(1)
            .mount(&server)
            .await;
        mount_media_redirect(&server, "300", MEDIA_ID).await;

        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("img")).unwrap();
        std::fs::write(dir.path().join("img").join("x.png"), b"png").unwrap();

        let md = "![one](img/x.png)\n\n![two](img/x.png)\n";
        let outcome = embed_images(
            &client(&server),
            "PROJ-1",
            md,
            EmbedOptions {
                upload_images: true,
                base_dir: Some(dir.path()),
                dry_run: false,
            },
        )
        .await
        .unwrap();
        let embedded = format!("(){{type=file id={MEDIA_ID} collection=\"\"}}");
        assert_eq!(
            outcome.markdown,
            format!("![one]{embedded}\n\n![two]{embedded}\n")
        );
        assert_eq!(outcome.uploaded.len(), 1);
        assert_eq!(outcome.uploaded[0].id, "300");
    }

    #[tokio::test]
    async fn embed_images_reuses_attachment_with_same_name_and_size() {
        let server = MockServer::start().await;
        mount_attachments(
            &server,
            serde_json::json!([
                {"id": "7", "filename": "x.png", "mimeType": "image/png", "size": 3, "content": "https://x/7"},
                {"id": "8", "filename": "x.png", "mimeType": "image/png", "size": 999, "content": "https://x/8"}
            ]),
        )
        .await;
        Mock::given(method("POST"))
            .and(path("/rest/api/3/issue/PROJ-1/attachments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
            .expect(0)
            .mount(&server)
            .await;
        mount_media_redirect(&server, "7", MEDIA_ID).await;

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("x.png"), b"png").unwrap();

        let outcome = embed_images(
            &client(&server),
            "PROJ-1",
            "![x](x.png)\n",
            EmbedOptions {
                upload_images: true,
                base_dir: Some(dir.path()),
                dry_run: false,
            },
        )
        .await
        .unwrap();
        assert!(outcome.markdown.contains(MEDIA_ID));
        assert!(outcome.uploaded.is_empty());
    }

    #[tokio::test]
    async fn embed_images_dry_run_uploads_nothing() {
        let server = MockServer::start().await;
        mount_attachments(&server, serde_json::json!([])).await;
        Mock::given(method("POST"))
            .and(path("/rest/api/3/issue/PROJ-1/attachments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
            .expect(0)
            .mount(&server)
            .await;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("x.png"), b"png").unwrap();

        let outcome = embed_images(
            &client(&server),
            "PROJ-1",
            "![x](x.png)\n",
            EmbedOptions {
                upload_images: true,
                base_dir: Some(dir.path()),
                dry_run: true,
            },
        )
        .await
        .unwrap();
        assert_eq!(outcome.markdown, "![x](x.png)\n");
        assert!(outcome.warnings[0].contains("Dry run: would upload 1 local image(s)"));
    }

    #[tokio::test]
    async fn embed_images_relative_path_without_base_dir_errors() {
        let server = MockServer::start().await;
        mount_attachments(&server, serde_json::json!([])).await;
        let err = embed_images(
            &client(&server),
            "PROJ-1",
            "![x](img/x.png)\n",
            EmbedOptions {
                upload_images: true,
                base_dir: None,
                dry_run: false,
            },
        )
        .await
        .unwrap_err();
        assert!(err
            .to_string()
            .contains("Cannot resolve relative image path"));
    }

    #[tokio::test]
    async fn embed_images_missing_local_file_errors() {
        let server = MockServer::start().await;
        mount_attachments(&server, serde_json::json!([])).await;
        let dir = tempfile::tempdir().unwrap();
        let err = embed_images(
            &client(&server),
            "PROJ-1",
            "![x](nope.png)\n",
            EmbedOptions {
                upload_images: true,
                base_dir: Some(dir.path()),
                dry_run: false,
            },
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("Failed to read image file"));
    }

    // ── Confluence ──────────────────────────────────────────────────

    fn confluence_api(server: &MockServer) -> ConfluenceApi {
        ConfluenceApi::new(client(server))
    }

    #[test]
    fn newest_attachment_compares_digits_numerically() {
        let list = [embed("att99", "a.png"), embed("att100", "a.png")];
        assert_eq!(newest_attachment(list.iter()).unwrap().id, "att100");
    }

    #[tokio::test]
    async fn confluence_store_lists_all_pages_with_media_from_file_id() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/wiki/api/v2/pages/12345/attachments"))
            .and(wiremock::matchers::query_param("cursor", "next-1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "results": [{"id": "att2", "title": "b.png", "fileSize": 4, "fileId": "f-2"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/wiki/api/v2/pages/12345/attachments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "results": [{"id": "att1", "title": "a.png", "fileSize": 3, "fileId": "f-1"}],
                "_links": {"next": "/wiki/api/v2/pages/12345/attachments?cursor=next-1"}
            })))
            .mount(&server)
            .await;

        let api = confluence_api(&server);
        let store = ConfluenceAttachmentStore::new(&api, "12345");
        let list = store.list().await.unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].filename, "a.png");
        assert_eq!(
            list[1].media,
            Some(MediaRef {
                media_id: "f-2".to_string(),
                collection: "contentId-12345".to_string(),
            })
        );
        assert_eq!(store.container(), "page 12345");
    }

    #[tokio::test]
    async fn confluence_store_media_ref_fetches_missing_file_id() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/wiki/api/v2/attachments/att7"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "att7", "title": "x.png", "pageId": "12345", "fileId": "f-7"
            })))
            .expect(1)
            .mount(&server)
            .await;
        let api = confluence_api(&server);
        let store = ConfluenceAttachmentStore::new(&api, "12345");
        let media = store.media_ref(&embed("att7", "x.png")).await.unwrap();
        assert_eq!(media.media_id, "f-7");
        assert_eq!(media.collection, "contentId-12345");
    }

    #[tokio::test]
    async fn confluence_store_media_ref_without_file_id_errors() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/wiki/api/v2/attachments/att7"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "att7", "title": "x.png"
            })))
            .mount(&server)
            .await;
        let api = confluence_api(&server);
        let store = ConfluenceAttachmentStore::new(&api, "12345");
        let err = store.media_ref(&embed("att7", "x.png")).await.unwrap_err();
        assert!(err.to_string().contains("no file ID for attachment att7"));
    }

    #[tokio::test]
    async fn embed_images_with_confluence_resolves_and_uploads() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/wiki/api/v2/pages/12345/attachments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "results": [{"id": "att1", "title": "existing.png", "fileSize": 3, "fileId": "f-1"}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/wiki/rest/api/content/12345/child/attachment"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "results": [{
                    "id": "att2",
                    "title": "new.png",
                    "extensions": {"mediaType": "image/png", "fileSize": 3, "fileId": "f-2"},
                    "container": {"id": "12345"}
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("new.png"), b"png").unwrap();

        let api = confluence_api(&server);
        let store = ConfluenceAttachmentStore::new(&api, "12345");
        let outcome = embed_images_with(
            &store,
            "![a](attachment:existing.png)\n\n![b](new.png)\n",
            EmbedOptions {
                upload_images: true,
                base_dir: Some(dir.path()),
                dry_run: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(
            outcome.markdown,
            "![a](){type=file id=f-1 collection=contentId-12345}\n\n\
             ![b](){type=file id=f-2 collection=contentId-12345}\n"
        );
        assert_eq!(outcome.uploaded.len(), 1);
        assert_eq!(outcome.uploaded[0].id, "att2");
    }

    #[tokio::test]
    async fn describe_confluence_upload_adds_media_fields() {
        let server = MockServer::start().await;
        let api = confluence_api(&server);
        let attachment = ConfluenceAttachment {
            id: "att2".to_string(),
            title: "new.png".to_string(),
            media_type: Some("image/png".to_string()),
            file_size: Some(3),
            download_url: None,
            version: Some(1),
            page_id: Some("12345".to_string()),
            file_id: Some("f-2".to_string()),
        };
        let (described, warnings) = describe_confluence_upload(&api, "12345", attachment).await;
        assert!(warnings.is_empty());
        assert_eq!(described.media_id.as_deref(), Some("f-2"));
        assert_eq!(described.collection.as_deref(), Some("contentId-12345"));
        assert_eq!(
            described.jfm.as_deref(),
            Some("![new.png](){type=file id=f-2 collection=contentId-12345}")
        );
    }

    #[tokio::test]
    async fn embed_body_reports_uploads_and_skips_bodies_without_images() {
        // No images: no API call (the unreachable client would fail).
        let unreachable = AtlassianClient::new("http://127.0.0.1:1", "u@t.com", "t").unwrap();
        let store = JiraAttachmentStore::new(&unreachable, "PROJ-1");
        let (body, notes) = embed_body(&store, "plain".to_string(), None, true, false)
            .await
            .unwrap();
        assert_eq!(body, "plain");
        assert!(notes.is_empty());
    }
}
