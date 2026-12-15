//! [`ProjectSource`]: where a fill, a brush or a procedural input takes its values from
//! (`DataSourceUniform`, `DataSourceBitmap`, `DataSourceProcedural`, `DataSourceReference`, `DataSourceText`).

use super::channel::ChannelMask;
use super::effect::Levels;
use super::procedural::Procedural;
use super::raw_entry::RawEntry;

/// One source. `channels` says which channels it feeds (one bit per uniform value in fills; a set of
/// channels for a material graph; 0 inside masks).
#[derive(Debug, Clone, PartialEq)]
pub enum ProjectSource {
    /// A constant value. Colours are stored **linear** (Verified); grey channels repeat the value 3 times.
    Uniform(UniformSource),
    /// An image resource (`/<name>?version=<id>` or `resource://…`).
    Bitmap(BitmapSource),
    /// A compiled-graph material, generator or brush shape (a graph package) with its parameter values.
    Procedural(ProceduralSource),
    /// The content of an anchor point elsewhere in the stack.
    Reference(ReferenceSource),
    /// Text drawn in a font resource the file carries.
    Text(TextSource),
    /// A class the model does not know.
    Other(RawEntry),
}

#[derive(Debug, Clone, PartialEq)]
pub struct UniformSource {
    pub uid: Option<u64>,
    pub channels: ChannelMask,
    pub color: [f32; 3],
    pub opacity: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BitmapSource {
    pub uid: Option<u64>,
    pub channels: ChannelMask,
    /// `DataBitmap.urlToBitmapRes`; empty if the source has no bitmap.
    pub url: String,
}

/// The `strokeWires` bit of an alpha whose stamp cycle starts at a stamp drawn from the stroke's seed (Inferred: Ink
/// Random carries it and starts 18 stamps in; Ink Dirty, the same graph without it, starts at 0).
pub const STROKE_WIRE_RANDOM_START: u32 = 32;
/// The `strokeWires` bit of an alpha rendered with a different random seed per stamp of its cycle (Inferred: the
/// charcoal brushes, whose graph has no `stampIndex`, carry it with `stampCycleCount` 16).
pub const STROKE_WIRE_SEED: u32 = 4;

#[derive(Debug, Clone, PartialEq)]
pub struct ProceduralSource {
    pub uid: Option<u64>,
    pub channels: ChannelMask,
    /// `mode` enum: 0 single output (brush shapes, grey generators), 1 material, 2 seen on generators
    /// in masks (Observed counts: 0 ×13890, 2 ×2529, 1 ×524).
    pub mode: u64,
    /// `stampCycleCount`: how many stamps a dynamic brush alpha (one with `stampIndex`) cycles through, 0 if not stored.
    /// The reference app renders that many, `stampIndex` 0 … n − 1, with the graph's own `stampCycleCount` set to n as well.
    pub stamp_cycle: u32,
    /// `strokeWires`: a bit set over what the stroke feeds into the alpha, 0 if not stored. Seen (Inferred from the
    /// presets that carry each bit): 1 and 2 on every alpha with `stampIndex`/`stampCycleCount`; 32 on Ink Random and
    /// the Wiggly brushes, where the stamp cycle starts at a drawn stamp ([`STROKE_WIRE_RANDOM_START`]).
    pub stroke_wires: u32,
    pub procedural: Option<Procedural>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceSource {
    pub uid: Option<u64>,
    pub channels: ChannelMask,
    /// `DataReference.source`: uid of the anchor effect (`DataActionAnchor`) this reads from.
    pub anchor_uid: Option<u64>,
    /// `DataReference.sourceLabel`, often empty.
    pub anchor_label: String,
    /// `levels`: applied to what is read.
    pub levels: Option<Levels>,
    /// `DataReference.bindings`: (`source` channel bit read from the anchor, `output` channel bit written; 0 = the
    /// mask's grey).
    pub bindings: Vec<(u64, u64)>,
    /// `mode` (2 ×430, 0 ×31, 1 ×6; meaning not known).
    pub mode: u64,
    /// `alphaMatte`: 0 reads the anchor's channel as it is; 1 (seen only on masks reading their own layer's content
    /// anchor, BaseColor bound) matches the original only as the anchor's coverage, not its colour (Inferred from one
    /// file: USV2_BadDragon, logo masks).
    pub alpha_matte: u64,
}

/// `DataSourceText`: text drawn in a font into an image of its own, which the fill lays on like a bitmap. The meanings
/// are read from the field names (Inferred); none is measured.
#[derive(Debug, Clone, PartialEq)]
pub struct TextSource {
    pub uid: Option<u64>,
    pub channels: ChannelMask,
    /// `text`: one or more lines.
    pub text: String,
    /// `urlToFontRes`: the font resource (`/<name>?version=<id>.ttf`).
    pub font_url: String,
    /// `size`: the text's size when `auto_size` is off.
    pub size: f32,
    /// `autoSize`: the text sized to the image, inside `auto_padding`.
    pub auto_size: bool,
    /// `autoPadding`: the margin left around auto-sized text (x, y), as a share of the image.
    pub auto_padding: [f32; 2],
    /// `letterSpacing`, `lineSpacing`.
    pub letter_spacing: f32,
    pub line_spacing: f32,
    /// `horizontalAlignment`, `verticalAlignment` (enums).
    pub horizontal_alignment: u64,
    pub vertical_alignment: u64,
    /// `offset`: the text moved within the image (x, y).
    pub offset: [f32; 2],
    /// `foregroundColor`, `backgroundColor`, `backgroundOpacity`, `opacity`.
    pub foreground: [f32; 3],
    pub background: [f32; 3],
    pub background_opacity: f32,
    pub opacity: f32,
    /// `resolutionOverride` (enum) and `manualResolutionOverride` (width, height): the image's size.
    pub resolution_override: u64,
    pub manual_resolution: [i32; 2],
}

impl ProjectSource {
    pub fn channels(&self) -> ChannelMask {
        match self {
            ProjectSource::Uniform(s) => s.channels,
            ProjectSource::Bitmap(s) => s.channels,
            ProjectSource::Procedural(s) => s.channels,
            ProjectSource::Reference(s) => s.channels,
            ProjectSource::Text(s) => s.channels,
            ProjectSource::Other(_) => ChannelMask::default(),
        }
    }

    /// Short kind name for summaries ("uniform", "bitmap", …).
    pub fn kind(&self) -> &'static str {
        match self {
            ProjectSource::Uniform(_) => "uniform",
            ProjectSource::Bitmap(_) => "bitmap",
            ProjectSource::Procedural(_) => "procedural",
            ProjectSource::Reference(_) => "reference",
            ProjectSource::Text(_) => "text",
            ProjectSource::Other(_) => "other",
        }
    }
}
