use std::{
    borrow::Cow,
    collections::HashMap,
    fmt::Write as _,
    ops::{ControlFlow, Range},
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

use gpuicn::{
    app::{AppConfig, run},
    button::{Button, ButtonVariant},
    select::{Select, SelectEvent, SelectItem, SelectState},
    theme::{ThemeMode, UiTheme},
    title_bar::{TitleBar, title_bar_window_options},
};
use gpui_kit::{
    App as GpuiApp, AppContext as _, Background, ClickEvent, Context, Div, Entity, FontWeight,
    HighlightStyle, Hsla, InteractiveElement as _, IntoElement, ParentElement as _, Render, Rgba,
    SharedString, Stateful, StatefulInteractiveElement as _, Styled as _, StyledText, Subscription,
    Task, Window, WindowOptions,
    component::{
        Theme,
        table::{Column, DataTable, TableDelegate, TableEvent, TableState},
    },
    div, prelude::FluentBuilder as _, px, rgb, size,
};
use sas7bdat::{ColumnBuffer, Dataset as SasDataset, DecodeMode, LogicalType};

#[derive(Debug, PartialEq)]
enum Cell {
    Number(f64),
    Text(Box<str>),
    Bytes(Box<[u8]>),
    Missing(Option<char>),
}

impl Cell {
    fn number(value: f64) -> Self {
        if value.is_nan() {
            Self::Missing(sas7bdat::special_missing_tag(value.to_bits()))
        } else {
            Self::Number(value)
        }
    }

    fn display(&self) -> String {
        match self {
            Self::Number(value) => value.to_string(),
            Self::Text(value) => format!("{value:?}"),
            Self::Bytes(bytes) => {
                let mut hex = String::from("0x");
                for byte in bytes {
                    let _ = write!(hex, "{byte:02X}");
                }
                hex
            }
            Self::Missing(Some(tag)) => format!(".{tag}"),
            Self::Missing(None) => ".".into(),
        }
    }
}

#[derive(Default)]
struct Dataset {
    names: Vec<String>,
    columns: Vec<Vec<Cell>>,
    rows: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColumnDiff {
    Same,
    Changed,
    LeftOnly,
    RightOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowDiff {
    Same,
    Changed,
    LeftOnly,
    RightOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CellDiff {
    Same,
    Changed,
    LeftOnly,
    RightOnly,
}

struct AlignedColumn {
    name: String,
    left: Option<usize>,
    right: Option<usize>,
    diff: ColumnDiff,
    changed_cells: usize,
}

struct DiffData {
    left: Dataset,
    right: Dataset,
    columns: Vec<AlignedColumn>,
    row_diffs: Vec<RowDiff>,
    diff_count: usize,
    changed_cells: usize,
    left_only_rows: usize,
    right_only_rows: usize,
    changed_rows: usize,
    left_only_cols: usize,
    right_only_cols: usize,
    changed_cols: usize,
}

impl DiffData {
    fn build(left: Dataset, right: Dataset) -> Self {
        let mut columns: Vec<_> = left.names.iter().enumerate().map(|(index, name)| {
            AlignedColumn {
                name: name.clone(),
                left: Some(index),
                right: None,
                diff: ColumnDiff::LeftOnly,
                changed_cells: 0,
            }
        }).collect();
        let by_name: HashMap<_, _> = left.names.iter().enumerate()
            .map(|(index, name)| (name.to_ascii_uppercase(), index)).collect();
        for (index, name) in right.names.iter().enumerate() {
            if let Some(&existing) = by_name.get(&name.to_ascii_uppercase()) {
                columns[existing].right = Some(index);
            } else {
                columns.push(AlignedColumn {
                    name: name.clone(),
                    left: None,
                    right: Some(index),
                    diff: ColumnDiff::RightOnly,
                    changed_cells: 0,
                });
            }
        }

        let common_rows = left.rows.min(right.rows);
        let total_rows = left.rows.max(right.rows);
        let row_len_diff = left.rows.abs_diff(right.rows);

        let mut diff_count = 0;
        let mut changed_cells = 0;
        let mut left_only_cols = 0;
        let mut right_only_cols = 0;
        let mut changed_cols = 0;

        for column in &mut columns {
            match (column.left, column.right) {
                (Some(left_ix), Some(right_ix)) => {
                    let left_col = &left.columns[left_ix];
                    let right_col = &right.columns[right_ix];
                    let changed_on_common = left_col.iter().zip(right_col)
                        .filter(|(lv, rv)| lv != rv).count();
                    column.changed_cells = changed_on_common;
                    column.diff = if changed_on_common > 0 {
                        changed_cols += 1;
                        ColumnDiff::Changed
                    } else {
                        ColumnDiff::Same
                    };
                    changed_cells += changed_on_common;
                    diff_count += changed_on_common + row_len_diff;
                }
                (Some(_), None) => {
                    column.diff = ColumnDiff::LeftOnly;
                    column.changed_cells = left.rows;
                    left_only_cols += 1;
                    diff_count += left.rows;
                }
                (None, Some(_)) => {
                    column.diff = ColumnDiff::RightOnly;
                    column.changed_cells = right.rows;
                    right_only_cols += 1;
                    diff_count += right.rows;
                }
                (None, None) => {
                    column.diff = ColumnDiff::Same;
                    column.changed_cells = 0;
                }
            }
        }

        let mut left_only_rows = 0;
        let mut right_only_rows = 0;
        let mut changed_rows = 0;
        let row_diffs = (0..total_rows).map(|row| {
            if row >= right.rows {
                left_only_rows += 1;
                RowDiff::LeftOnly
            } else if row >= left.rows {
                right_only_rows += 1;
                RowDiff::RightOnly
            } else {
                debug_assert!(row < common_rows);
                let any_changed = columns.iter().any(|column| {
                    matches!(
                        (column.left, column.right),
                        (Some(left_ix), Some(right_ix))
                            if left.columns[left_ix][row] != right.columns[right_ix][row]
                    )
                });
                if any_changed {
                    changed_rows += 1;
                    RowDiff::Changed
                } else {
                    RowDiff::Same
                }
            }
        }).collect();

        Self {
            left,
            right,
            columns,
            row_diffs,
            diff_count,
            changed_cells,
            left_only_rows,
            right_only_rows,
            changed_rows,
            left_only_cols,
            right_only_cols,
            changed_cols,
        }
    }

    fn rows(&self) -> usize {
        self.left.rows.max(self.right.rows)
    }

    fn row_diff(&self, row: usize) -> RowDiff {
        self.row_diffs.get(row).copied().unwrap_or(RowDiff::Same)
    }

    fn cells(&self, row: usize, column: usize) -> (Option<&Cell>, Option<&Cell>) {
        let column = &self.columns[column];
        (
            column.left.and_then(|index| self.left.columns[index].get(row)),
            column.right.and_then(|index| self.right.columns[index].get(row)),
        )
    }

    fn cell_diff(&self, row: usize, column: usize) -> CellDiff {
        match self.cells(row, column) {
            (Some(left), Some(right)) if left == right => CellDiff::Same,
            (None, None) => CellDiff::Same,
            (Some(_), None) => CellDiff::LeftOnly,
            (None, Some(_)) => CellDiff::RightOnly,
            (Some(_), Some(_)) => CellDiff::Changed,
        }
    }
}

#[derive(Clone, Copy)]
struct DiffPalette {
    removed_bg: Rgba,
    removed_row_bg: Rgba,
    removed_emphasis_bg: Rgba,
    removed_char_bg: Rgba,
    removed_fg: Rgba,
    removed_bar: Rgba,
    removed_border: Rgba,
    added_bg: Rgba,
    added_row_bg: Rgba,
    added_emphasis_bg: Rgba,
    added_char_bg: Rgba,
    added_fg: Rgba,
    added_bar: Rgba,
    added_border: Rgba,
    changed_bg: Rgba,
    changed_row_bg: Rgba,
    changed_fg: Rgba,
    changed_bar: Rgba,
    changed_border: Rgba,
}

impl DiffPalette {
    fn from_theme(theme: &UiTheme) -> Self {
        let colors = &theme.colors;
        match theme.mode {
            ThemeMode::Light => Self {
                removed_bg: rgb(0xffebe9),
                removed_row_bg: rgb(0xfff5f5),
                removed_emphasis_bg: rgb(0xffd7d5),
                removed_char_bg: rgb(0xffbdb8),
                removed_fg: rgb(0xb91c1c),
                removed_bar: colors.destructive,
                removed_border: colors.destructive.opacity(0.45),
                added_bg: rgb(0xe6ffec),
                added_row_bg: rgb(0xf2fff6),
                added_emphasis_bg: rgb(0xabf2bc),
                added_char_bg: rgb(0x9be9a8),
                added_fg: rgb(0x15803d),
                added_bar: colors.success,
                added_border: colors.success.opacity(0.45),
                changed_bg: rgb(0xfff8c5),
                changed_row_bg: rgb(0xfffbeb),
                changed_fg: rgb(0xb45309),
                changed_bar: colors.warning,
                changed_border: colors.warning.opacity(0.45),
            },
            ThemeMode::Dark => Self {
                removed_bg: colors.destructive.opacity(0.18),
                removed_row_bg: colors.destructive.opacity(0.10),
                removed_emphasis_bg: colors.destructive.opacity(0.32),
                removed_char_bg: colors.destructive.opacity(0.42),
                removed_fg: rgb(0xffa198),
                removed_bar: colors.destructive,
                removed_border: colors.destructive.opacity(0.50),
                added_bg: colors.success.opacity(0.18),
                added_row_bg: colors.success.opacity(0.10),
                added_emphasis_bg: colors.success.opacity(0.30),
                added_char_bg: colors.success.opacity(0.38),
                added_fg: rgb(0x7ee787),
                added_bar: colors.success,
                added_border: colors.success.opacity(0.50),
                changed_bg: colors.warning.opacity(0.16),
                changed_row_bg: colors.warning.opacity(0.08),
                changed_fg: rgb(0xfbbf24),
                changed_bar: colors.warning,
                changed_border: colors.warning.opacity(0.50),
            },
        }
    }
}

fn display_cell(cell: Option<&Cell>) -> String {
    cell.map_or_else(|| "[不存在]".into(), Cell::display)
}

fn is_invisible_tag_char(ch: char) -> bool {
    if ch == ' ' {
        return false;
    }
    if ch.is_control() || ch.is_whitespace() {
        return true;
    }
    matches!(
        ch as u32,
        0x00AD
            | 0x034F
            | 0x061C
            | 0x115F..=0x1160
            | 0x17B4..=0x17B5
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x206F
            | 0x3164
            | 0xFE00..=0xFE0F
            | 0xFEFF
            | 0xFFA0
            | 0xFFF9..=0xFFFB
            | 0xE0000..=0xE01EF
    )
}

fn invisible_hex(ch: char) -> String {
    let code = ch as u32;
    if code <= 0xFF {
        format!("0x{code:02X}")
    } else if code <= 0xFFFF {
        format!("0x{code:04X}")
    } else {
        format!("0x{code:X}")
    }
}

fn diff_chars(left: &str, right: &str) -> (Vec<(char, bool)>, Vec<(char, bool)>) {
    let a: Vec<char> = left.chars().collect();
    let b: Vec<char> = right.chars().collect();

    let mut prefix = 0;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }

    let mut suffix = 0;
    while suffix < a.len() - prefix
        && suffix < b.len() - prefix
        && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let a_mid = &a[prefix..a.len() - suffix];
    let b_mid = &b[prefix..b.len() - suffix];
    let m = a_mid.len();
    let n = b_mid.len();

    let mut left_out = Vec::with_capacity(a.len());
    let mut right_out = Vec::with_capacity(b.len());

    for &ch in &a[..prefix] {
        left_out.push((ch, false));
    }
    for &ch in &b[..prefix] {
        right_out.push((ch, false));
    }

    if m == 0 || n == 0 || m.saturating_mul(n) > 250_000 {
        for &ch in a_mid {
            left_out.push((ch, true));
        }
        for &ch in b_mid {
            right_out.push((ch, true));
        }
    } else {
        let cols = n + 1;
        let mut dp = vec![0u32; (m + 1) * cols];
        for i in (0..m).rev() {
            for j in (0..n).rev() {
                dp[i * cols + j] = if a_mid[i] == b_mid[j] {
                    dp[(i + 1) * cols + (j + 1)] + 1
                } else {
                    dp[(i + 1) * cols + j].max(dp[i * cols + (j + 1)])
                };
            }
        }
        let mut i = 0;
        let mut j = 0;
        while i < m && j < n {
            if a_mid[i] == b_mid[j] {
                left_out.push((a_mid[i], false));
                right_out.push((b_mid[j], false));
                i += 1;
                j += 1;
            } else if dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)] {
                left_out.push((a_mid[i], true));
                i += 1;
            } else {
                right_out.push((b_mid[j], true));
                j += 1;
            }
        }
        while i < m {
            left_out.push((a_mid[i], true));
            i += 1;
        }
        while j < n {
            right_out.push((b_mid[j], true));
            j += 1;
        }
    }

    for &ch in &a[a.len() - suffix..] {
        left_out.push((ch, false));
    }
    for &ch in &b[b.len() - suffix..] {
        right_out.push((ch, false));
    }

    (left_out, right_out)
}

#[derive(Debug, PartialEq, Eq)]
enum DetailSegment {
    Text {
        text: String,
        changed_ranges: Vec<Range<usize>>,
    },
    InvisibleTag {
        hex: String,
        changed: bool,
    },
}

fn build_detail_segments(chars: &[(char, bool)]) -> Vec<DetailSegment> {
    let mut segments = Vec::new();
    let mut text = String::new();
    let mut changed_ranges: Vec<Range<usize>> = Vec::new();

    for &(ch, changed) in chars {
        if is_invisible_tag_char(ch) {
            if !text.is_empty() {
                segments.push(DetailSegment::Text {
                    text: std::mem::take(&mut text),
                    changed_ranges: std::mem::take(&mut changed_ranges),
                });
            }
            segments.push(DetailSegment::InvisibleTag {
                hex: invisible_hex(ch),
                changed,
            });
        } else {
            let start = text.len();
            text.push(ch);
            let end = text.len();
            if changed {
                if let Some(last) = changed_ranges.last_mut() && last.end == start {
                    last.end = end;
                } else {
                    changed_ranges.push(start..end);
                }
            }
        }
    }

    if !text.is_empty() {
        segments.push(DetailSegment::Text {
            text,
            changed_ranges,
        });
    }

    segments
}

fn detail_text(cell: &Cell) -> (Cow<'_, str>, &'static str, bool) {
    match cell {
        Cell::Text(s) => (Cow::Borrowed(s), "文本", true),
        Cell::Number(v) => (Cow::Owned(v.to_string()), "数值", false),
        Cell::Bytes(_) => (Cow::Owned(cell.display()), "原始字节", false),
        Cell::Missing(_) => (Cow::Owned(cell.display()), "缺失值", false),
    }
}

struct DetailSide {
    type_label: &'static str,
    is_text: bool,
    segments: Option<Vec<DetailSegment>>,
}

struct Grid(DiffData);

impl Grid {
    fn cell_text(&self, row: usize, column: usize) -> (String, bool) {
        let (left, right) = self.0.cells(row, column);
        if left == right {
            (left.map(Cell::display).unwrap_or_default(), false)
        } else {
            (format!("{} → {}", display_cell(left), display_cell(right)), true)
        }
    }
}

impl TableDelegate for Grid {
    fn columns_count(&self, _: &GpuiApp) -> usize {
        self.0.columns.len() + 1
    }

    fn rows_count(&self, _: &GpuiApp) -> usize {
        self.0.rows()
    }

    fn column(&self, col: usize, _: &GpuiApp) -> Column {
        if col == 0 {
            return Column::new("row-number", "行号")
                .width(px(84.))
                .p_0()
                .fixed_left()
                .selectable(false);
        }
        let column = &self.0.columns[col - 1];
        let label = match (column.left, column.right) {
            (None, Some(_)) => format!("{}（仅右）", column.name),
            (Some(_), None) => format!("{}（仅左）", column.name),
            _ => column.name.clone(),
        };
        Column::new(format!("sas-column-{col}"), label)
            .width(px(210.))
            .resizable(true)
            .p_0()
    }

    fn th_bg(&self, col: usize, cx: &GpuiApp) -> Option<Background> {
        if col == 0 {
            return None;
        }
        let palette = DiffPalette::from_theme(UiTheme::read(cx));
        match self.0.columns[col - 1].diff {
            ColumnDiff::LeftOnly => Some(palette.removed_bg.into()),
            ColumnDiff::RightOnly => Some(palette.added_bg.into()),
            ColumnDiff::Changed => Some(palette.changed_bg.into()),
            ColumnDiff::Same => None,
        }
    }

    fn render_th(
        &mut self,
        col: usize,
        _: &mut Window,
        cx: &mut Context<TableState<Self>>,
    ) -> impl IntoElement {
        if col == 0 {
            return div()
                .size_full()
                .flex()
                .items_center()
                .px(px(8.))
                .child("行号")
                .into_any_element();
        }
        let palette = DiffPalette::from_theme(UiTheme::read(cx));
        let column = &self.0.columns[col - 1];
        let row = div()
            .size_full()
            .flex()
            .items_center()
            .gap(px(6.))
            .pl(px(8.))
            .pr(px(4.))
            .min_w_0();
        match column.diff {
            ColumnDiff::LeftOnly => row
                .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).text_color(palette.removed_bar).child("-"))
                .child(div().flex_1().min_w_0().truncate().font_weight(FontWeight::SEMIBOLD).text_color(palette.removed_fg).child(column.name.clone()))
                .child(diff_pill("仅左", palette.removed_emphasis_bg, palette.removed_fg))
                .into_any_element(),
            ColumnDiff::RightOnly => row
                .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).text_color(palette.added_bar).child("+"))
                .child(div().flex_1().min_w_0().truncate().font_weight(FontWeight::SEMIBOLD).text_color(palette.added_fg).child(column.name.clone()))
                .child(diff_pill("仅右", palette.added_emphasis_bg, palette.added_fg))
                .into_any_element(),
            ColumnDiff::Changed => row
                .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).text_color(palette.changed_bar).child("~"))
                .child(div().flex_1().min_w_0().truncate().font_weight(FontWeight::SEMIBOLD).text_color(palette.changed_fg).child(column.name.clone()))
                .child(diff_pill(column.changed_cells.to_string(), palette.changed_row_bg, palette.changed_fg))
                .into_any_element(),
            ColumnDiff::Same => row
                .child(div().flex_1().min_w_0().truncate().child(column.name.clone()))
                .into_any_element(),
        }
    }

    fn render_tr(
        &mut self,
        row: usize,
        _: &mut Window,
        cx: &mut Context<TableState<Self>>,
    ) -> Stateful<Div> {
        let palette = DiffPalette::from_theme(UiTheme::read(cx));
        let tr = div().id(("row", row));
        match self.0.row_diff(row) {
            RowDiff::LeftOnly => tr.bg(palette.removed_row_bg),
            RowDiff::RightOnly => tr.bg(palette.added_row_bg),
            RowDiff::Changed => tr.bg(palette.changed_row_bg),
            RowDiff::Same => tr,
        }
    }

    fn render_td(
        &mut self,
        row: usize,
        col: usize,
        _: &mut Window,
        cx: &mut Context<TableState<Self>>,
    ) -> impl IntoElement {
        let theme = UiTheme::read(cx);
        let colors = &theme.colors;
        let palette = DiffPalette::from_theme(theme);

        if col == 0 {
            let line_no = (row + 1).to_string();
            return match self.0.row_diff(row) {
                RowDiff::LeftOnly => div()
                    .size_full()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .px(px(8.))
                    .border_l(px(3.))
                    .border_color(palette.removed_bar)
                    .bg(palette.removed_bg)
                    .text_color(palette.removed_fg)
                    .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).child("-"))
                    .child(line_no)
                    .into_any_element(),
                RowDiff::RightOnly => div()
                    .size_full()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .px(px(8.))
                    .border_l(px(3.))
                    .border_color(palette.added_bar)
                    .bg(palette.added_bg)
                    .text_color(palette.added_fg)
                    .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).child("+"))
                    .child(line_no)
                    .into_any_element(),
                RowDiff::Changed => div()
                    .size_full()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .px(px(8.))
                    .border_l(px(3.))
                    .border_color(palette.changed_bar)
                    .bg(palette.changed_bg)
                    .text_color(palette.changed_fg)
                    .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).child("~"))
                    .child(line_no)
                    .into_any_element(),
                RowDiff::Same => div()
                    .size_full()
                    .flex()
                    .items_center()
                    .pl(px(11.))
                    .pr(px(8.))
                    .text_color(colors.muted_foreground)
                    .child(line_no)
                    .into_any_element(),
            };
        }

        let (left, right) = self.0.cells(row, col - 1);
        match self.0.cell_diff(row, col - 1) {
            CellDiff::Same => div()
                .size_full()
                .flex()
                .items_center()
                .px(px(8.))
                .overflow_hidden()
                .child(div().w_full().truncate().child(left.map(Cell::display).unwrap_or_default()))
                .into_any_element(),
            CellDiff::LeftOnly => div()
                .size_full()
                .flex()
                .items_center()
                .gap(px(4.))
                .px(px(8.))
                .overflow_hidden()
                .bg(palette.removed_bg)
                .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).text_color(palette.removed_bar).child("-"))
                .child(div().flex_1().min_w_0().truncate().text_color(palette.removed_fg).child(left.map(Cell::display).unwrap_or_default()))
                .into_any_element(),
            CellDiff::RightOnly => div()
                .size_full()
                .flex()
                .items_center()
                .gap(px(4.))
                .px(px(8.))
                .overflow_hidden()
                .bg(palette.added_bg)
                .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).text_color(palette.added_bar).child("+"))
                .child(div().flex_1().min_w_0().truncate().text_color(palette.added_fg).child(right.map(Cell::display).unwrap_or_default()))
                .into_any_element(),
            CellDiff::Changed => div()
                .size_full()
                .flex()
                .items_center()
                .gap(px(4.))
                .px(px(6.))
                .overflow_hidden()
                .bg(palette.changed_bg)
                .child(
                    div()
                        .flex_initial()
                        .min_w_0()
                        .rounded(px(3.))
                        .px(px(5.))
                        .py(px(1.))
                        .bg(palette.removed_emphasis_bg)
                        .text_color(palette.removed_fg)
                        .truncate()
                        .child(format!("- {}", left.map(Cell::display).unwrap_or_default())),
                )
                .child(
                    div()
                        .flex_shrink_0()
                        .text_xs()
                        .text_color(colors.muted_foreground)
                        .child("→"),
                )
                .child(
                    div()
                        .flex_initial()
                        .min_w_0()
                        .rounded(px(3.))
                        .px(px(5.))
                        .py(px(1.))
                        .bg(palette.added_emphasis_bg)
                        .text_color(palette.added_fg)
                        .truncate()
                        .child(format!("+ {}", right.map(Cell::display).unwrap_or_default())),
                )
                .into_any_element(),
        }
    }

    fn cell_label(&self, row: usize, col: usize, _: &GpuiApp) -> Option<SharedString> {
        Some(if col == 0 { (row + 1).to_string() } else { self.cell_text(row, col - 1).0 }.into())
    }

    fn render_empty(&mut self, _: &mut Window, cx: &mut Context<TableState<Self>>) -> impl IntoElement {
        div().size_full().flex().items_center().justify_center()
            .text_color(UiTheme::read(cx).colors.muted_foreground).child("两个数据集均无数据行")
    }
}

fn diff_pill(text: impl Into<SharedString>, bg: Rgba, fg: Rgba) -> impl IntoElement {
    div()
        .flex_shrink_0()
        .rounded(px(4.))
        .px(px(5.))
        .py(px(1.))
        .bg(bg)
        .text_xs()
        .font_weight(FontWeight::MEDIUM)
        .text_color(fg)
        .child(text.into())
}

struct FileSide {
    dir: Option<PathBuf>,
    files: Vec<PathBuf>,
    select: Entity<SelectState>,
}

impl FileSide {
    fn selected(&self, cx: &GpuiApp) -> Option<&PathBuf> {
        let index = self.select.read(cx).value()?.parse::<usize>().ok()?;
        self.files.get(index)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    modified: Option<SystemTime>,
}

fn file_stamp(path: &Path) -> Option<FileStamp> {
    let meta = std::fs::metadata(path).ok()?;
    Some(FileStamp {
        len: meta.len(),
        modified: meta.modified().ok(),
    })
}

fn fix_table_selection_overlay(cx: &mut GpuiApp) {
    if !cx.has_global::<Theme>() {
        return;
    }
    let theme = UiTheme::read(cx);
    let alpha = if theme.mode == ThemeMode::Dark { 0.16 } else { 0.10 };
    let overlay: Hsla = theme.colors.info.opacity(alpha).into();
    let border: Hsla = theme.colors.info.opacity(0.85).into();
    let component = cx.global_mut::<Theme>();
    component.table_active = overlay;
    component.tokens.table_active = overlay.into();
    component.table_active_border = border;
}

struct App {
    sides: [FileSide; 2],
    _file_events: [Subscription; 2],
    _theme_subscription: Subscription,
    _watch_task: Task<()>,
    grid: Option<Entity<TableState<Grid>>>,
    grid_events: Option<Subscription>,
    selected_cell: Option<(usize, usize)>,
    choosing_folder: bool,
    comparing: bool,
    compare_gen: u64,
    compared_paths: (Option<PathBuf>, Option<PathBuf>),
    watched_stamps: (Option<FileStamp>, Option<FileStamp>),
    status: String,
}

impl App {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        fix_table_selection_overlay(cx);
        let _theme_subscription = cx.observe_global::<UiTheme>(|_, cx| {
            fix_table_selection_overlay(cx);
        });
        let sides = std::array::from_fn(|_| FileSide {
            dir: None,
            files: Vec::new(),
            select: cx.new(|cx| SelectState::new([], window, cx)),
        });
        let file_events = std::array::from_fn(|i| cx.subscribe_in(
            &sides[i].select, window, |this, _, _: &SelectEvent, window, cx| {
                this.start_compare(window, cx);
            },
        ));
        let _watch_task = Self::spawn_watcher(window, cx);
        Self {
            sides,
            _file_events: file_events,
            _theme_subscription,
            _watch_task,
            grid: None,
            grid_events: None,
            selected_cell: None,
            choosing_folder: false,
            comparing: false,
            compare_gen: 0,
            compared_paths: (None, None),
            watched_stamps: (None, None),
            status: "选择任意一侧 SAS 文件即可自动比较".into(),
        }
    }

    fn clear_grid(&mut self) {
        self.grid_events = None;
        self.grid = None;
        self.selected_cell = None;
    }

    fn clear_side(&mut self, side: usize, window: &mut Window, cx: &mut Context<Self>) {
        self.sides[side].select.update(cx, |select, cx| select.set_value(None, window, cx));
        self.start_compare(window, cx);
    }

    fn choose_folder(&mut self, side: usize, window: &mut Window, cx: &mut Context<Self>) {
        if self.choosing_folder { return; }
        self.choosing_folder = true;
        cx.notify();
        let receiver = cx.prompt_for_paths(gpui_kit::PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("选择包含 SAS 文件的文件夹".into()),
        });
        let background = cx.background_executor().clone();
        cx.spawn_in(window, async move |view, cx| {
            let result = match receiver.await {
                Ok(Ok(Some(paths))) => {
                    if let Some(path) = paths.into_iter().next() {
                        background.spawn(async move {
                            list_sas_files(&path).map(|files| Some((path, files)))
                        }).await
                    } else { Ok(None) }
                }
                Ok(Ok(None)) => Ok(None),
                Ok(Err(error)) => Err(format!("无法选择文件夹：{error}")),
                Err(_) => Err("文件夹对话框未返回结果".into()),
            };
            let _ = view.update_in(cx, |this, window, cx| {
                this.choosing_folder = false;
                match result {
                    Ok(Some((dir, files))) => {
                        let empty = files.is_empty();
                        let side = &mut this.sides[side];
                        side.dir = Some(dir);
                        side.files = files;
                        side.select.update(cx, |select, cx| {
                            select.set_value(None, window, cx);
                            select.set_items(side.files.iter().enumerate().map(|(i, path)| {
                                SelectItem::new(i.to_string(), file_name(path))
                            }), cx);
                        });
                        if this.sides.iter().any(|s| s.selected(cx).is_some()) {
                            this.start_compare(window, cx);
                        } else {
                            this.compare_gen += 1;
                            this.comparing = false;
                            this.compared_paths = (None, None);
                            this.watched_stamps = (None, None);
                            this.clear_grid();
                            this.status = if empty {
                                "该文件夹下未找到 SAS7BDAT 文件".into()
                            } else {
                                "选择任意一侧 SAS 文件即可自动比较".into()
                            };
                        }
                    }
                    Ok(None) => {}
                    Err(error) => this.status = error,
                }
                cx.notify();
            });
        }).detach();
    }

    fn start_compare(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let left = self.sides[0].selected(cx).cloned();
        let right = self.sides[1].selected(cx).cloned();
        self.compare_gen += 1;
        let generation = self.compare_gen;

        if left.is_none() && right.is_none() {
            self.clear_grid();
            self.comparing = false;
            self.compared_paths = (None, None);
            self.watched_stamps = (None, None);
            self.status = "选择任意一侧 SAS 文件即可自动比较".into();
            cx.notify();
            return;
        }

        let same_paths = self.compared_paths == (left.clone(), right.clone());
        if !same_paths {
            self.clear_grid();
            self.compared_paths = (left.clone(), right.clone());
        }
        self.comparing = true;
        self.status = "正在读取并比较数据…".into();
        cx.notify();

        let background = cx.background_executor().clone();
        cx.spawn_in(window, async move |view, cx| {
            let mut attempt = 0;
            let (stamps, result) = loop {
                attempt += 1;
                let left_path = left.clone();
                let right_path = right.clone();
                let (stamps, result) = background.spawn(async move {
                    let stamps = (
                        left_path.as_deref().and_then(file_stamp),
                        right_path.as_deref().and_then(file_stamp),
                    );
                    let result = compare_files(left_path.as_deref(), right_path.as_deref());
                    (stamps, result)
                }).await;
                if result.is_ok() || attempt >= 3 {
                    break (stamps, result);
                }
                background.timer(Duration::from_millis(450)).await;
            };
            let _ = view.update_in(cx, |this, window, cx| {
                if this.compare_gen != generation {
                    return;
                }
                this.comparing = false;
                this.watched_stamps = stamps;
                match result {
                    Ok(data) => {
                        let rows = data.rows();
                        let cols = data.columns.len();
                        if same_paths && let Some(grid) = &this.grid {
                            grid.update(cx, |table, cx| {
                                table.delegate_mut().0 = data;
                                table.refresh(cx);
                            });
                            if let Some((row, col)) = this.selected_cell && (row >= rows || col >= cols) {
                                this.selected_cell = None;
                            }
                        } else {
                            let grid = cx.new(|cx| {
                                TableState::new(Grid(data), window, cx)
                                    .cell_selectable(true)
                                    .row_header(false)
                                    .row_selectable(false)
                            });
                            this.grid_events = Some(cx.subscribe_in(&grid, window, |this, _, event, _, cx| {
                                if let TableEvent::SelectCell(row, col) = *event && col > 0 {
                                    this.selected_cell = Some((row, col - 1));
                                    cx.notify();
                                }
                            }));
                            this.selected_cell = None;
                            this.grid = Some(grid);
                        }
                    }
                    Err(error) => {
                        this.clear_grid();
                        this.status = error;
                    }
                }
                cx.notify();
            });
        }).detach();
    }

    fn spawn_watcher(window: &mut Window, cx: &mut Context<Self>) -> Task<()> {
        let background = cx.background_executor().clone();
        cx.spawn_in(window, async move |view, cx| {
            loop {
                background.timer(Duration::from_millis(500)).await;
                let Ok((dirs, known_files, selected, watched_stamps, comparing, select_open)) =
                    view.read_with(cx, |this, cx| (
                        [this.sides[0].dir.clone(), this.sides[1].dir.clone()],
                        [this.sides[0].files.clone(), this.sides[1].files.clone()],
                        (this.sides[0].selected(cx).cloned(), this.sides[1].selected(cx).cloned()),
                        this.watched_stamps,
                        this.comparing,
                        [this.sides[0].select.read(cx).is_open(), this.sides[1].select.read(cx).is_open()],
                    ))
                else {
                    break;
                };
                if dirs[0].is_none() && dirs[1].is_none() && selected.0.is_none() && selected.1.is_none() {
                    continue;
                }
                let bg = background.clone();
                let dirs_for_bg = dirs.clone();
                let selected_for_bg = selected.clone();
                let (stamps_changed, updated_files) = background.spawn(async move {
                    let mut stamps = (
                        selected_for_bg.0.as_deref().and_then(file_stamp),
                        selected_for_bg.1.as_deref().and_then(file_stamp),
                    );
                    let stamps_changed = !comparing
                        && (selected_for_bg.0.is_some() || selected_for_bg.1.is_some())
                        && stamps != watched_stamps;
                    if stamps_changed {
                        for _ in 0..4 {
                            bg.timer(Duration::from_millis(150)).await;
                            let next = (
                                selected_for_bg.0.as_deref().and_then(file_stamp),
                                selected_for_bg.1.as_deref().and_then(file_stamp),
                            );
                            if next == stamps {
                                break;
                            }
                            stamps = next;
                        }
                    }
                    let updated_files: [Option<Vec<PathBuf>>; 2] = std::array::from_fn(|i| {
                        if let Some(dir) = dirs_for_bg[i].as_deref()
                            && !select_open[i]
                            && let Ok(files) = list_sas_files(dir)
                            && files != known_files[i]
                        {
                            Some(files)
                        } else {
                            None
                        }
                    });
                    (stamps_changed, updated_files)
                }).await;

                if !stamps_changed && updated_files[0].is_none() && updated_files[1].is_none() {
                    continue;
                }

                let Ok(()) = view.update_in(cx, |this, window, cx| {
                    let mut changed_ui = false;
                    for (i, new_files) in updated_files.into_iter().enumerate() {
                        let Some(new_files) = new_files else { continue };
                        if this.sides[i].dir != dirs[i] || this.sides[i].select.read(cx).is_open() {
                            continue;
                        }
                        let prev = this.sides[i].selected(cx).cloned();
                        let restored_index = prev
                            .as_ref()
                            .and_then(|path| new_files.iter().position(|candidate| candidate == path));
                        // Keep current selection intact during transient delete+recreate writes.
                        if prev.is_some() && restored_index.is_none() {
                            continue;
                        }
                        let side = &mut this.sides[i];
                        side.files = new_files;
                        side.select.update(cx, |select, cx| {
                            select.set_items(side.files.iter().enumerate().map(|(idx, path)| {
                                SelectItem::new(idx.to_string(), file_name(path))
                            }), cx);
                            if let Some(idx) = restored_index {
                                select.set_value(Some(idx.to_string().into()), window, cx);
                            }
                        });
                        changed_ui = true;
                    }
                    if stamps_changed
                        && !this.comparing
                        && (this.sides[0].selected(cx).cloned(), this.sides[1].selected(cx).cloned()) == selected
                    {
                        this.start_compare(window, cx);
                    } else if changed_ui {
                        cx.notify();
                    }
                }) else {
                    break;
                };
            }
        })
    }
}

fn file_name(path: &Path) -> String {
    path.file_name().unwrap_or(path.as_os_str()).to_string_lossy().into_owned()
}

fn list_sas_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let list = || -> std::io::Result<Vec<PathBuf>> {
        let mut files = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("sas7bdat"))
                && path.metadata()?.is_file()
            {
                files.push(path);
            }
        }
        files.sort_by_cached_key(|path| (file_name(path).to_lowercase(), path.clone()));
        Ok(files)
    };
    list().map_err(|error| format!("无法读取文件夹 {}：{error}", dir.display()))
}

fn sas_encoding(label: Option<&str>) -> Option<&'static encoding_rs::Encoding> {
    use encoding_rs::{BIG5, Encoding, GBK, SHIFT_JIS, UTF_8};
    match label.map(str::to_ascii_uppercase).as_deref() {
        None => Some(UTF_8),
        Some("CP950" | "BIG-5" | "WINDOWS-950") => Some(BIG5),
        Some("WINDOWS-936" | "CP936" | "CP1381") => Some(GBK),
        Some("WINDOWS-932" | "CP932") => Some(SHIFT_JIS),
        Some(label) => Encoding::for_label(label.as_bytes()),
    }
}

fn character_cell(bytes: &[u8], encoding: Option<&'static encoding_rs::Encoding>) -> Cell {
    match encoding.and_then(|encoding| encoding.decode_without_bom_handling_and_without_replacement(bytes)) {
        Some(text) => Cell::Text(text.trim_end_matches(' ').into()),
        None => Cell::Bytes(bytes.into()),
    }
}

fn load_dataset(path: &Path) -> Result<Dataset, String> {
    let source = SasDataset::open(path).map_err(|error| format!("无法打开 {}：{error}", path.display()))?;
    let encoding = sas_encoding(source.metadata().encoding.as_deref());
    let mut data = Dataset {
        names: source.columns().iter().map(|column| column.name().to_owned()).collect(),
        columns: source.columns().iter().map(|_| Vec::new()).collect(),
        rows: 0,
    };
    // The batch API retains the NaN payload for special missing values, unlike the row API.
    source.scan().with_decode_mode(DecodeMode::TypedLossless).visit_batches(|batch| {
        for ((target, column), meta) in data.columns.iter_mut().zip(batch.columns).zip(source.columns()) {
            match column {
                ColumnBuffer::F64(buffer) => target.extend(buffer.values.iter().copied().map(Cell::number)),
                ColumnBuffer::RawBytes(buffer) => {
                    for offsets in buffer.offsets.windows(2) {
                        let bytes = &buffer.data[offsets[0] as usize..offsets[1] as usize];
                        let text_encoding = if meta.logical_type == LogicalType::String { encoding } else { None };
                        target.push(character_cell(bytes, text_encoding));
                    }
                }
                _ => return Err(sas7bdat::Error::decode("unexpected lossless column type")),
            }
        }
        data.rows += batch.row_count;
        Ok(ControlFlow::Continue(()))
    }).map_err(|error| format!("无法解码 {}：{error}", path.display()))?;
    Ok(data)
}

fn compare_files(left: Option<&Path>, right: Option<&Path>) -> Result<DiffData, String> {
    let left = match left {
        Some(path) => load_dataset(path).map_err(|error| format!("左侧：{error}"))?,
        None => Dataset::default(),
    };
    let right = match right {
        Some(path) => load_dataset(path).map_err(|error| format!("右侧：{error}"))?,
        None => Dataset::default(),
    };
    Ok(DiffData::build(left, right))
}

impl Render for App {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = UiTheme::read(cx);
        let colors = theme.colors.clone();
        let mono_font = theme.fonts.mono.clone();
        let palette = DiffPalette::from_theme(theme);
        let browse_left = cx.listener(|this, _, window, cx| this.choose_folder(0, window, cx));
        let browse_right = cx.listener(|this, _, window, cx| this.choose_folder(1, window, cx));
        let clear_left = cx.listener(|this, _, window, cx| this.clear_side(0, window, cx));
        let clear_right = cx.listener(|this, _, window, cx| this.clear_side(1, window, cx));
        let has_left = self.sides[0].selected(cx).is_some();
        let has_right = self.sides[1].selected(cx).is_some();
        let any_selected = has_left || has_right;
        let compared_sides = (self.compared_paths.0.is_some(), self.compared_paths.1.is_some());
        let status_bar = match &self.grid {
            Some(grid) => diff_summary_bar(&grid.read(cx).delegate().0, compared_sides, palette, colors.muted_foreground).into_any_element(),
            None => div().text_color(colors.muted_foreground).child(self.status.clone()).into_any_element(),
        };
        let hint = if self.comparing {
            Some("正在刷新…")
        } else if any_selected {
            Some("已开启本地变动自动刷新")
        } else {
            None
        };
        let detail = self.grid.as_ref().zip(self.selected_cell).and_then(|(grid, (row, col))| {
            let data = &grid.read(cx).delegate().0;
            let column = data.columns.get(col)?;
            let (left_cell, right_cell) = data.cells(row, col);
            let diff = data.cell_diff(row, col);
            let (left_side, right_side) = match (left_cell, right_cell) {
                (Some(left), Some(right)) if diff == CellDiff::Changed => {
                    let (left_raw, left_type, left_is_text) = detail_text(left);
                    let (right_raw, right_type, right_is_text) = detail_text(right);
                    let (left_chars, right_chars) = diff_chars(&left_raw, &right_raw);
                    (
                        DetailSide {
                            type_label: left_type,
                            is_text: left_is_text,
                            segments: Some(build_detail_segments(&left_chars)),
                        },
                        DetailSide {
                            type_label: right_type,
                            is_text: right_is_text,
                            segments: Some(build_detail_segments(&right_chars)),
                        },
                    )
                }
                (Some(left), Some(right)) => {
                    let (left_raw, left_type, left_is_text) = detail_text(left);
                    let (right_raw, right_type, right_is_text) = detail_text(right);
                    let left_chars: Vec<_> = left_raw.chars().map(|ch| (ch, false)).collect();
                    let right_chars: Vec<_> = right_raw.chars().map(|ch| (ch, false)).collect();
                    (
                        DetailSide {
                            type_label: left_type,
                            is_text: left_is_text,
                            segments: Some(build_detail_segments(&left_chars)),
                        },
                        DetailSide {
                            type_label: right_type,
                            is_text: right_is_text,
                            segments: Some(build_detail_segments(&right_chars)),
                        },
                    )
                }
                (Some(left), None) => {
                    let (left_raw, left_type, left_is_text) = detail_text(left);
                    let left_chars: Vec<_> = left_raw.chars().map(|ch| (ch, false)).collect();
                    (
                        DetailSide {
                            type_label: left_type,
                            is_text: left_is_text,
                            segments: Some(build_detail_segments(&left_chars)),
                        },
                        DetailSide {
                            type_label: "不存在",
                            is_text: false,
                            segments: None,
                        },
                    )
                }
                (None, Some(right)) => {
                    let (right_raw, right_type, right_is_text) = detail_text(right);
                    let right_chars: Vec<_> = right_raw.chars().map(|ch| (ch, false)).collect();
                    (
                        DetailSide {
                            type_label: "不存在",
                            is_text: false,
                            segments: None,
                        },
                        DetailSide {
                            type_label: right_type,
                            is_text: right_is_text,
                            segments: Some(build_detail_segments(&right_chars)),
                        },
                    )
                }
                (None, None) => (
                    DetailSide {
                        type_label: "不存在",
                        is_text: false,
                        segments: None,
                    },
                    DetailSide {
                        type_label: "不存在",
                        is_text: false,
                        segments: None,
                    },
                ),
            };
            Some((
                format!("第 {} 行 · {}", row + 1, column.name),
                diff,
                left_side,
                right_side,
            ))
        });
        div().size_full().flex().flex_col()
            .bg(colors.background).text_color(colors.foreground)
            .child(
                TitleBar::new()
                    .page(true)
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("SAS 数据集对比")),
            )
            .child(
                div().flex_1().min_h_0().flex().flex_col().gap(px(12.)).p(px(16.))
                    .child(div().flex().gap(px(12.))
                        .child(folder_card("左侧数据集", &self.sides[0], true, has_left, self.choosing_folder, colors.border, palette, browse_left, clear_left))
                        .child(folder_card("右侧数据集", &self.sides[1], false, has_right, self.choosing_folder, colors.border, palette, browse_right, clear_right)))
                    .child(div().flex().items_center().justify_between().gap(px(12.))
                        .child(div().flex_1().min_w_0().child(status_bar))
                        .children(hint.map(|text| {
                            div().flex_shrink_0().text_xs().text_color(colors.muted_foreground).child(text)
                        })))
                    .child(div().flex_1().min_h_0().min_w_0().overflow_hidden().child(match &self.grid {
                        Some(grid) => DataTable::new(grid).accessibility_label("SAS 数据集差异表").into_any_element(),
                        None => div().size_full().flex().items_center().justify_center()
                            .rounded(px(8.)).border_1().border_color(colors.border)
                            .text_color(colors.muted_foreground).child(if self.comparing {
                                "正在比较…"
                            } else { "选择任意一侧 SAS 文件后将自动比较" }).into_any_element(),
                    }))
                    .children(detail.map(|(label, diff, left_side, right_side)| {
                        let (badge_label, badge_bg, badge_fg) = match diff {
                            CellDiff::Changed => ("值变更", palette.changed_bg, palette.changed_fg),
                            CellDiff::LeftOnly => ("仅左", palette.removed_bg, palette.removed_fg),
                            CellDiff::RightOnly => ("仅右", palette.added_bg, palette.added_fg),
                            CellDiff::Same => ("一致", colors.muted, colors.muted_foreground),
                        };
                        let has_left = left_side.segments.is_some();
                        let has_right = right_side.segments.is_some();
                        let left_title = if diff != CellDiff::Same && has_left { "- 左侧值" } else { "左侧值" };
                        let right_title = if diff != CellDiff::Same && has_right { "+ 右侧值" } else { "右侧值" };
                        div().flex().flex_col().gap(px(4.)).flex_shrink_0()
                            .child(div().flex().items_center().gap(px(8.))
                                .child(div().font_weight(FontWeight::SEMIBOLD).child(label))
                                .child(diff_pill(badge_label, badge_bg, badge_fg)))
                            .child(div().flex().gap(px(12.))
                                .child(value_detail("left-value-detail", left_title, left_side, true, diff, palette, &colors, mono_font.clone()))
                                .child(value_detail("right-value-detail", right_title, right_side, false, diff, palette, &colors, mono_font.clone())))
                    }))
                    .child(legend_bar(palette, colors.muted_foreground)),
            )
    }
}

fn diff_summary_bar(
    data: &DiffData,
    sides: (bool, bool),
    palette: DiffPalette,
    muted: Rgba,
) -> impl IntoElement {
    let mut bar = div().flex().flex_wrap().items_center().gap(px(8.)).text_sm();
    match sides {
        (true, false) => {
            bar = bar.child(diff_pill("左侧 vs 空数据集", palette.removed_bg, palette.removed_fg));
        }
        (false, true) => {
            bar = bar.child(diff_pill("空数据集 vs 右侧", palette.added_bg, palette.added_fg));
        }
        _ => {}
    }
    if data.diff_count == 0 && data.left_only_cols == 0 && data.right_only_cols == 0 {
        return bar
            .child(diff_pill("✓ 完全一致", palette.added_bg, palette.added_fg))
            .child(div().text_color(muted).child(format!("共 {} 行 · {} 列", data.rows(), data.columns.len())));
    }
    if data.changed_cells > 0 {
        bar = bar.child(diff_pill(format!("~ {} 处值变更", data.changed_cells), palette.changed_bg, palette.changed_fg));
    }
    if data.diff_count != data.changed_cells {
        bar = bar.child(div().text_xs().text_color(muted).child(format!("{} 个差异单元格", data.diff_count)));
    }
    bar = bar.child(div().text_xs().text_color(muted).child(format!("行({}/{})", data.left.rows, data.right.rows)));
    if data.left_only_rows > 0 {
        bar = bar.child(diff_pill(format!("-{} 仅左行", data.left_only_rows), palette.removed_bg, palette.removed_fg));
    }
    if data.right_only_rows > 0 {
        bar = bar.child(diff_pill(format!("+{} 仅右行", data.right_only_rows), palette.added_bg, palette.added_fg));
    }
    if data.changed_rows > 0 {
        bar = bar.child(diff_pill(format!("~{} 变更行", data.changed_rows), palette.changed_bg, palette.changed_fg));
    }
    bar = bar.child(div().text_xs().text_color(muted).child(format!("列({})", data.columns.len())));
    if data.left_only_cols > 0 {
        bar = bar.child(diff_pill(format!("-{} 仅左列", data.left_only_cols), palette.removed_bg, palette.removed_fg));
    }
    if data.right_only_cols > 0 {
        bar = bar.child(diff_pill(format!("+{} 仅右列", data.right_only_cols), palette.added_bg, palette.added_fg));
    }
    if data.changed_cols > 0 {
        bar = bar.child(diff_pill(format!("~{} 变更列", data.changed_cols), palette.changed_bg, palette.changed_fg));
    }
    bar
}

fn legend_bar(palette: DiffPalette, muted: Rgba) -> impl IntoElement {
    div()
        .flex()
        .flex_wrap()
        .items_center()
        .gap(px(12.))
        .text_xs()
        .text_color(muted)
        .child(legend_swatch("-", "仅左（删除）", palette.removed_bg, palette.removed_border, palette.removed_fg))
        .child(legend_swatch("+", "仅右（新增）", palette.added_bg, palette.added_border, palette.added_fg))
        .child(
            div().flex().items_center().gap(px(4.))
                .child(div().rounded(px(3.)).px(px(4.)).py(px(1.)).bg(palette.changed_bg).border_1().border_color(palette.changed_border).text_color(palette.changed_fg).font_weight(FontWeight::BOLD).child("~"))
                .child("值变更（")
                .child(div().rounded(px(3.)).px(px(4.)).bg(palette.removed_emphasis_bg).text_color(palette.removed_fg).child("- 左值"))
                .child("→")
                .child(div().rounded(px(3.)).px(px(4.)).bg(palette.added_emphasis_bg).text_color(palette.added_fg).child("+ 右值"))
                .child("）"),
        )
        .child("按行序和变量名对齐 · [不存在] ≠ SAS 缺失值 · 单击单元格查看完整值")
}

fn legend_swatch(symbol: &'static str, label: &'static str, bg: Rgba, border: Rgba, fg: Rgba) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap(px(4.))
        .child(
            div()
                .rounded(px(3.))
                .px(px(4.))
                .py(px(1.))
                .bg(bg)
                .border_1()
                .border_color(border)
                .text_color(fg)
                .font_weight(FontWeight::BOLD)
                .child(symbol),
        )
        .child(label)
}

fn folder_card(
    title: &'static str,
    side: &FileSide,
    is_left: bool,
    has_selection: bool,
    choosing_folder: bool,
    border: Rgba,
    palette: DiffPalette,
    browse: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
    clear: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
) -> impl IntoElement {
    let path = side.dir.as_ref().map_or("尚未选择文件夹".into(), |path| path.display().to_string());
    let placeholder = if side.dir.is_none() {
        "请先选择文件夹"
    } else if side.files.is_empty() {
        "未找到 SAS7BDAT 文件"
    } else { "选择 SAS7BDAT 文件" };
    let (badge, badge_bg, badge_fg, accent_bar, clear_id) = if is_left {
        ("-", palette.removed_bg, palette.removed_fg, palette.removed_bar, "clear-left")
    } else {
        ("+", palette.added_bg, palette.added_fg, palette.added_bar, "clear-right")
    };
    div().flex_1().min_w_0().flex().overflow_hidden()
        .rounded(px(8.)).border_1().border_color(border)
        .child(div().w(px(3.)).flex_shrink_0().bg(accent_bar))
        .child(
            div().flex_1().min_w_0().flex().flex_col().gap(px(8.)).p(px(12.))
                .child(div().flex().items_center().justify_between().gap(px(8.))
                    .child(div().flex().items_center().gap(px(6.))
                        .child(diff_pill(badge, badge_bg, badge_fg))
                        .child(div().font_weight(FontWeight::SEMIBOLD).child(title)))
                    .child(div().flex().items_center().gap(px(6.))
                        .when(has_selection, |row| {
                            row.child(Button::new(clear_id).variant(ButtonVariant::Ghost)
                                .label("清空").on_click(clear))
                        })
                        .child(Button::new(title).variant(ButtonVariant::Outline).disabled(choosing_folder)
                            .label("选择文件夹…").on_click(browse))))
                .child(div().text_sm().truncate().child(path))
                .child(Select::new(&side.select).w_full().aria_label(title)
                    .placeholder(placeholder).disabled(side.files.is_empty())),
        )
}

fn value_detail(
    id: &'static str,
    label: &'static str,
    side: DetailSide,
    is_left: bool,
    diff: CellDiff,
    palette: DiffPalette,
    colors: &gpuicn::UiColors,
    mono_font: SharedString,
) -> impl IntoElement {
    let has_value = side.segments.is_some();
    let active_diff = diff != CellDiff::Same && has_value;
    let (border, bg, title_fg, emphasis_fg, emphasis_bg, char_bg, bar) = if is_left {
        (
            if active_diff { palette.removed_border } else { colors.border },
            active_diff.then_some(palette.removed_row_bg),
            if active_diff { palette.removed_fg } else { colors.foreground },
            palette.removed_fg,
            palette.removed_emphasis_bg,
            palette.removed_char_bg,
            palette.removed_bar,
        )
    } else {
        (
            if active_diff { palette.added_border } else { colors.border },
            active_diff.then_some(palette.added_row_bg),
            if active_diff { palette.added_fg } else { colors.foreground },
            palette.added_fg,
            palette.added_emphasis_bg,
            palette.added_char_bg,
            palette.added_bar,
        )
    };
    let is_one_sided_present =
        matches!((diff, is_left), (CellDiff::LeftOnly, true) | (CellDiff::RightOnly, false));
    let quote_color = colors.muted_foreground.opacity(0.65);

    let mut box_el = div()
        .id(id)
        .flex_1()
        .min_w_0()
        .h(px(80.))
        .p(px(8.))
        .rounded(px(6.))
        .border_1()
        .border_color(border)
        .overflow_y_scroll()
        .text_sm();
    if let Some(bg) = bg {
        box_el = box_el.bg(bg);
    }

    let header = div()
        .flex()
        .items_center()
        .gap(px(6.))
        .mb(px(4.))
        .child(div().font_weight(FontWeight::SEMIBOLD).text_color(title_fg).child(label))
        .child(div().text_xs().text_color(colors.muted_foreground).child(side.type_label));

    let body = match side.segments {
        None => div()
            .font_family(mono_font)
            .text_color(colors.muted_foreground)
            .child("[不存在]")
            .into_any_element(),
        Some(segments) => {
            let base_fg = if is_one_sided_present {
                emphasis_fg
            } else {
                colors.foreground
            };
            let has_tags = segments
                .iter()
                .any(|seg| matches!(seg, DetailSegment::InvisibleTag { .. }));

            let render_tag = |hex: String, changed: bool| {
                let (tag_bg, tag_border, tag_fg, tag_weight) = if changed {
                    (char_bg, bar, emphasis_fg, FontWeight::BOLD)
                } else if is_one_sided_present {
                    (emphasis_bg, bar, emphasis_fg, FontWeight::BOLD)
                } else {
                    (colors.muted, colors.border, colors.muted_foreground, FontWeight::MEDIUM)
                };
                div()
                    .flex_shrink_0()
                    .rounded(px(4.))
                    .border_1()
                    .border_color(tag_border)
                    .bg(tag_bg)
                    .px(px(4.))
                    .py(px(1.))
                    .mx(px(1.))
                    .text_xs()
                    .font_weight(tag_weight)
                    .text_color(tag_fg)
                    .child(hex)
            };

            let render_styled_text = |text: String, changed_ranges: Vec<Range<usize>>| {
                let highlights = changed_ranges.into_iter().map(|range| {
                    (
                        range,
                        HighlightStyle {
                            background_color: Some(char_bg.into()),
                            color: Some(emphasis_fg.into()),
                            font_weight: Some(FontWeight::BOLD),
                            ..Default::default()
                        },
                    )
                });
                StyledText::new(text).with_highlights(highlights)
            };

            if !has_tags {
                let mut container = div()
                    .w_full()
                    .font_family(mono_font)
                    .whitespace_normal()
                    .text_color(base_fg);
                if side.is_text {
                    let (mut text, mut ranges) = match segments.into_iter().next() {
                        Some(DetailSegment::Text { text, changed_ranges }) => (text, changed_ranges),
                        _ => (String::new(), Vec::new()),
                    };
                    let end = text.len();
                    for range in &mut ranges {
                        range.start += 1;
                        range.end += 1;
                    }
                    let mut quoted = String::with_capacity(end + 2);
                    quoted.push('"');
                    quoted.push_str(&text);
                    quoted.push('"');
                    text = quoted;
                    let highlights = std::iter::once((
                        0..1,
                        HighlightStyle {
                            color: Some(quote_color.into()),
                            ..Default::default()
                        },
                    ))
                    .chain(ranges.into_iter().map(|range| {
                        (
                            range,
                            HighlightStyle {
                                background_color: Some(char_bg.into()),
                                color: Some(emphasis_fg.into()),
                                font_weight: Some(FontWeight::BOLD),
                                ..Default::default()
                            },
                        )
                    }))
                    .chain(std::iter::once((
                        (end + 1)..(end + 2),
                        HighlightStyle {
                            color: Some(quote_color.into()),
                            ..Default::default()
                        },
                    )));
                    container = container.child(StyledText::new(text).with_highlights(highlights));
                } else if let Some(DetailSegment::Text { text, changed_ranges }) =
                    segments.into_iter().next()
                {
                    container = container.child(render_styled_text(text, changed_ranges));
                }
                container.into_any_element()
            } else {
                let mut flow = div()
                    .w_full()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap_y(px(2.))
                    .font_family(mono_font)
                    .text_color(base_fg);
                if side.is_text {
                    flow = flow.child(div().flex_shrink_0().text_color(quote_color).child("\""));
                }
                for segment in segments {
                    match segment {
                        DetailSegment::Text { text, changed_ranges } => {
                            flow = flow.child(
                                div()
                                    .max_w_full()
                                    .whitespace_normal()
                                    .child(render_styled_text(text, changed_ranges)),
                            );
                        }
                        DetailSegment::InvisibleTag { hex, changed } => {
                            flow = flow.child(render_tag(hex, changed));
                        }
                    }
                }
                if side.is_text {
                    flow = flow.child(div().flex_shrink_0().text_color(quote_color).child("\""));
                }
                flow.into_any_element()
            }
        }
    };

    box_el.child(header).child(body)
}

fn main() {
    run(AppConfig::new("SAS 数据集对比").window_options(WindowOptions {
        window_min_size: Some(size(px(660.), px(500.))),
        ..title_bar_window_options()
    }), App::new);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dataset<const N: usize>(columns: [(&str, Vec<Cell>); N]) -> Dataset {
        let rows = columns.first().map_or(0, |(_, cells)| cells.len());
        let (names, columns) = columns.into_iter().map(|(name, cells)| {
            assert_eq!(cells.len(), rows);
            (name.to_owned(), cells)
        }).unzip();
        Dataset { names, columns, rows }
    }

    #[test]
    fn aligns_reordered_variables_without_ascii_case_differences() {
        let left = dataset([("ID", vec![Cell::Number(1.)]), ("NAME", vec![Cell::Text("中".into())])]);
        let right = dataset([("name", vec![Cell::Text("中".into())]), ("id", vec![Cell::Number(1.)])]);
        let diff = DiffData::build(left, right);
        assert_eq!(diff.diff_count, 0);
        assert_eq!(diff.columns[0].name, "ID");
        assert_eq!(diff.rows(), 1);
    }

    #[test]
    fn highlights_only_the_changed_cells_at_full_numeric_precision() {
        let number = 3.25_f64;
        let next_number = f64::from_bits(number.to_bits() + 1);
        let left = dataset([("N", vec![Cell::Number(number), Cell::Number(5.)]), ("T", vec![Cell::Text("旧".into()), Cell::Text("x".into())])]);
        let right = dataset([("N", vec![Cell::Number(next_number), Cell::Number(5.)]), ("T", vec![Cell::Text("新".into()), Cell::Text("x".into())])]);
        let grid = Grid(DiffData::build(left, right));
        assert_eq!(grid.0.diff_count, 2);
        assert!(grid.cell_text(0, 0).1);
        assert_eq!(grid.cell_text(0, 1), ("\"旧\" → \"新\"".into(), true));
        assert_eq!(grid.cell_text(1, 0), ("5".into(), false));
    }

    #[test]
    fn distinguishes_absent_rows_or_columns_from_sas_missing() {
        let left = dataset([("A", vec![Cell::Number(1.)]), ("LEFT", vec![Cell::Missing(None)])]);
        let right = dataset([("A", vec![Cell::Number(1.), Cell::Missing(Some('A'))]), ("RIGHT", vec![Cell::Number(3.), Cell::Number(4.)])]);
        let grid = Grid(DiffData::build(left, right));
        assert_eq!(grid.0.rows(), 2);
        assert_eq!(grid.0.diff_count, 4);
        assert_eq!(grid.cell_text(0, 1), (". → [不存在]".into(), true));
        assert_eq!(grid.cell_text(1, 0), ("[不存在] → .A".into(), true));
        assert_eq!(grid.cell_text(1, 1), (String::new(), false));
    }

    #[test]
    fn preserves_sas_special_missing_tags() {
        let a = Cell::number(f64::from_bits(0xFFFF_FD00_0000_0000));
        let a_alternate = Cell::number(f64::from_bits(0xFFFF_BE00_0000_0000));
        let b = Cell::number(f64::from_bits(0xFFFF_FC00_0000_0000));
        let ordinary = Cell::number(f64::from_bits(0xFFFF_FE00_0000_0000));
        assert_eq!(a, a_alternate);
        assert_ne!(a, b);
        assert_ne!(a, ordinary);
        assert_eq!(Cell::number(f64::from_bits(0xFFFF_FF00_0000_0000)).display(), "._");
    }

    #[test]
    fn decodes_character_values_and_preserves_undecodable_bytes() {
        let utf8 = character_cell(" 中文  ".as_bytes(), sas_encoding(Some("UTF-8")));
        let gbk = character_cell(b" \xD6\xD0\xCE\xC4 ", sas_encoding(Some("WINDOWS-936")));
        assert_eq!(utf8, Cell::Text(" 中文".into()));
        assert_eq!(utf8, gbk);
        assert_eq!(character_cell(b"\xFF", sas_encoding(None)).display(), "0xFF");
        assert_eq!(character_cell(b"  ", sas_encoding(None)).display(), "\"\"");
    }

    #[test]
    fn keeps_one_sided_columns_even_in_empty_datasets() {
        let diff = DiffData::build(dataset([("A", vec![])]), dataset([("B", vec![])]));
        assert_eq!(diff.rows(), 0);
        assert_eq!(diff.diff_count, 0);
        assert_eq!(diff.columns.len(), 2);
        assert_eq!(diff.columns[0].right, None);
        assert_eq!(diff.columns[1].left, None);
    }

    #[test]
    fn classifies_row_column_and_cell_diffs_independently() {
        let left = dataset([
            ("ID", vec![Cell::Number(1.), Cell::Number(2.), Cell::Number(3.)]),
            ("VAL", vec![Cell::Text("same".into()), Cell::Text("old".into()), Cell::Text("l".into())]),
            ("L_ONLY", vec![Cell::Number(10.), Cell::Number(20.), Cell::Number(30.)]),
        ]);
        let right = dataset([
            ("ID", vec![Cell::Number(1.), Cell::Number(2.)]),
            ("VAL", vec![Cell::Text("same".into()), Cell::Text("new".into())]),
            ("R_ONLY", vec![Cell::Number(100.), Cell::Number(200.)]),
        ]);
        let diff = DiffData::build(left, right);
        assert_eq!(diff.row_diff(0), RowDiff::Same);
        assert_eq!(diff.row_diff(1), RowDiff::Changed);
        assert_eq!(diff.row_diff(2), RowDiff::LeftOnly);
        assert_eq!(diff.columns[0].diff, ColumnDiff::Same);
        assert_eq!(diff.columns[0].changed_cells, 0);
        assert_eq!(diff.columns[1].diff, ColumnDiff::Changed);
        assert_eq!(diff.columns[1].changed_cells, 1);
        assert_eq!(diff.columns[2].diff, ColumnDiff::LeftOnly);
        assert_eq!(diff.columns[2].changed_cells, 3);
        assert_eq!(diff.columns[3].diff, ColumnDiff::RightOnly);
        assert_eq!(diff.columns[3].changed_cells, 2);
        assert_eq!(diff.cell_diff(0, 0), CellDiff::Same);
        assert_eq!(diff.cell_diff(1, 1), CellDiff::Changed);
        assert_eq!(diff.cell_diff(0, 2), CellDiff::LeftOnly);
        assert_eq!(diff.cell_diff(0, 3), CellDiff::RightOnly);
        assert_eq!(diff.cell_diff(2, 3), CellDiff::Same);
        assert_eq!(diff.changed_cells, 1);
        assert_eq!(diff.left_only_rows, 1);
        assert_eq!(diff.right_only_rows, 0);
        assert_eq!(diff.changed_rows, 1);
        assert_eq!(diff.left_only_cols, 1);
        assert_eq!(diff.right_only_cols, 1);
        assert_eq!(diff.changed_cols, 1);
        assert_eq!(diff.diff_count, 8);

        let right_longer = DiffData::build(
            dataset([("ID", vec![Cell::Number(1.)])]),
            dataset([("ID", vec![Cell::Number(1.), Cell::Number(2.)])]),
        );
        assert_eq!(right_longer.row_diff(0), RowDiff::Same);
        assert_eq!(right_longer.row_diff(1), RowDiff::RightOnly);
        assert_eq!(right_longer.columns[0].diff, ColumnDiff::Same);
        assert_eq!(right_longer.right_only_rows, 1);
        assert_eq!(right_longer.changed_cols, 0);
        assert_eq!(right_longer.changed_cells, 0);
    }

    #[test]
    fn compares_single_dataset_against_empty_dataset() {
        let left = dataset([
            ("ID", vec![Cell::Number(1.), Cell::Number(2.)]),
            ("NAME", vec![Cell::Text("a".into()), Cell::Text("b".into())]),
        ]);
        let left_only = DiffData::build(left, Dataset::default());
        assert_eq!(left_only.rows(), 2);
        assert_eq!(left_only.left_only_rows, 2);
        assert_eq!(left_only.right_only_rows, 0);
        assert_eq!(left_only.left_only_cols, 2);
        assert_eq!(left_only.right_only_cols, 0);
        assert_eq!(left_only.row_diff(0), RowDiff::LeftOnly);
        assert_eq!(left_only.columns[0].diff, ColumnDiff::LeftOnly);
        assert_eq!(left_only.cell_diff(0, 0), CellDiff::LeftOnly);

        let right = dataset([("X", vec![Cell::Number(9.)])]);
        let right_only = DiffData::build(Dataset::default(), right);
        assert_eq!(right_only.rows(), 1);
        assert_eq!(right_only.right_only_rows, 1);
        assert_eq!(right_only.left_only_rows, 0);
        assert_eq!(right_only.right_only_cols, 1);
        assert_eq!(right_only.row_diff(0), RowDiff::RightOnly);
        assert_eq!(right_only.columns[0].diff, ColumnDiff::RightOnly);
        assert_eq!(right_only.cell_diff(0, 0), CellDiff::RightOnly);

        let zero_row_cols = DiffData::build(dataset([("EMPTY_COL", vec![])]), Dataset::default());
        assert_eq!(zero_row_cols.rows(), 0);
        assert_eq!(zero_row_cols.diff_count, 0);
        assert_eq!(zero_row_cols.left_only_cols, 1);
    }

    #[test]
    fn file_stamp_detects_content_updates_and_missing_files() {
        let unique = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "sas_data_diff_stamp_{}_{}.tmp",
            std::process::id(),
            unique
        ));
        std::fs::write(&path, b"abc").unwrap();
        let first = file_stamp(&path);
        assert!(first.is_some());
        std::fs::write(&path, b"abcdef").unwrap();
        let second = file_stamp(&path);
        assert!(second.is_some());
        assert_ne!(first, second);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(file_stamp(&path), None);
    }

    #[test]
    fn invisible_char_hex_tags_exclude_regular_space() {
        assert!(!is_invisible_tag_char(' '));
        assert!(!is_invisible_tag_char('A'));
        assert!(!is_invisible_tag_char('中'));
        for (ch, expected) in [
            ('\0', "0x00"),
            ('\t', "0x09"),
            ('\n', "0x0A"),
            ('\r', "0x0D"),
            ('\u{00A0}', "0xA0"),
            ('\u{200B}', "0x200B"),
            ('\u{3000}', "0x3000"),
            ('\u{FEFF}', "0xFEFF"),
        ] {
            assert!(is_invisible_tag_char(ch), "expected {expected} to be tagged");
            assert_eq!(invisible_hex(ch), expected);
        }
    }

    #[test]
    fn char_level_diff_and_invisible_segmentation() {
        let (l, r) = diff_chars("RGT-419B-102-01001", "RGT-419B-102-01004");
        assert_eq!(
            build_detail_segments(&l),
            vec![DetailSegment::Text {
                text: "RGT-419B-102-01001".into(),
                changed_ranges: vec![17..18],
            }]
        );
        assert_eq!(
            build_detail_segments(&r),
            vec![DetailSegment::Text {
                text: "RGT-419B-102-01004".into(),
                changed_ranges: vec![17..18],
            }]
        );

        let (l, r) = diff_chars("a\tb\nc", "a\tb\r\nc");
        assert_eq!(
            build_detail_segments(&l),
            vec![
                DetailSegment::Text { text: "a".into(), changed_ranges: vec![] },
                DetailSegment::InvisibleTag { hex: "0x09".into(), changed: false },
                DetailSegment::Text { text: "b".into(), changed_ranges: vec![] },
                DetailSegment::InvisibleTag { hex: "0x0A".into(), changed: false },
                DetailSegment::Text { text: "c".into(), changed_ranges: vec![] },
            ]
        );
        assert_eq!(
            build_detail_segments(&r),
            vec![
                DetailSegment::Text { text: "a".into(), changed_ranges: vec![] },
                DetailSegment::InvisibleTag { hex: "0x09".into(), changed: false },
                DetailSegment::Text { text: "b".into(), changed_ranges: vec![] },
                DetailSegment::InvisibleTag { hex: "0x0D".into(), changed: true },
                DetailSegment::InvisibleTag { hex: "0x0A".into(), changed: false },
                DetailSegment::Text { text: "c".into(), changed_ranges: vec![] },
            ]
        );

        let (l, r) = diff_chars("a b", "a\u{00A0}b");
        assert_eq!(
            build_detail_segments(&l),
            vec![DetailSegment::Text {
                text: "a b".into(),
                changed_ranges: vec![1..2],
            }]
        );
        assert_eq!(
            build_detail_segments(&r),
            vec![
                DetailSegment::Text { text: "a".into(), changed_ranges: vec![] },
                DetailSegment::InvisibleTag { hex: "0xA0".into(), changed: true },
                DetailSegment::Text { text: "b".into(), changed_ranges: vec![] },
            ]
        );

        let (l, r) = diff_chars("中文旧值", "中文新值");
        assert_eq!(
            build_detail_segments(&l),
            vec![DetailSegment::Text {
                text: "中文旧值".into(),
                changed_ranges: vec![6..9],
            }]
        );
        assert_eq!(
            build_detail_segments(&r),
            vec![DetailSegment::Text {
                text: "中文新值".into(),
                changed_ranges: vec![6..9],
            }]
        );
    }
}
