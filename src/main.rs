#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod sas_format;

use sas_format::SasFormat;
use std::{
    borrow::Cow,
    cell::RefCell,
    collections::{HashMap, HashSet, VecDeque},
    fmt::Write as _,
    fs::File,
    io::{Read, Write as _},
    ops::{ControlFlow, Range},
    path::{Path, PathBuf},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime},
};

use gpuicn::{
    app::{AppConfig, run},
    button::{Button, ButtonSize, ButtonVariant},
    combobox::combobox,
    input::{Input, InputEvent, InputState},
    scroll_area::scroll_area_scrollbar_for,
    select::{SelectEvent, SelectItem, SelectState},
    theme::{Appearance, ThemeMode, UiTheme},
    title_bar::{TitleBar, title_bar_window_options},
};
use gpui_kit::{
    AnimationExt as _, AnyElement, App as GpuiApp, AppContext as _, Background, ClickEvent,
    ClipboardItem, Context, Div, Entity, Focusable as _, FontWeight, HighlightStyle, Hsla,
    InteractiveElement as _, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent,
    MouseMoveEvent, ParentElement as _, Pixels, Point, Render, Rgba, ScrollHandle, SharedString,
    SpringAnimation, SpringConfig, Stateful, StatefulInteractiveElement as _, Styled as _,
    StyledText, Subscription, Task, Window, WindowOptions,
    base::{POPUP_PRIORITY, ScrollbarMode, actions::SelectDown},
    component::{
        Theme,
        table::{Column, DataTable, TableDelegate, TableEvent, TableState},
    },
    deferred, div, point, prelude::FluentBuilder as _, px, rgb, size, svg,
};
use sas7bdat::{ColumnBuffer, ColumnMeta, Dataset as SasDataset, DatasetMetadata, DecodeMode, LogicalType};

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
            Self::Text(value) => value.to_string(),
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
    metadata: Option<DatasetMetadata>,
    variables: Vec<ColumnMeta>,
    names: Vec<String>,
    formats: Vec<Option<SasFormat>>,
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum DiffViewMode {
    #[default]
    Unified,
    Split,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GridPane {
    Unified,
    SplitLeft,
    SplitRight,
}

impl GridPane {
    fn for_hit(self, sides: (bool, bool)) -> Self {
        match (self, sides) {
            (Self::Unified, _) => Self::Unified,
            (_, (true, false)) => Self::SplitLeft,
            (_, (false, true)) => Self::SplitRight,
            _ => self,
        }
    }

    fn default_copy_mode(self) -> CopyMode {
        match self {
            Self::Unified => CopyMode::Display,
            Self::SplitLeft => CopyMode::LeftOnly,
            Self::SplitRight => CopyMode::RightOnly,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AlignedRow {
    left: Option<usize>,
    right: Option<usize>,
    diff: RowDiff,
}

#[derive(Clone)]
struct AlignedColumn {
    name: String,
    left: Option<usize>,
    right: Option<usize>,
    diff: ColumnDiff,
    changed_cells: usize,
}

fn hash_cell(cell: &Cell, state: &mut impl std::hash::Hasher) {
    use std::hash::Hash as _;
    match cell {
        Cell::Number(v) => {
            0u8.hash(state);
            let bits = if *v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() };
            bits.hash(state);
        }
        Cell::Text(s) => {
            1u8.hash(state);
            s.hash(state);
        }
        Cell::Bytes(b) => {
            2u8.hash(state);
            b.hash(state);
        }
        Cell::Missing(t) => {
            3u8.hash(state);
            t.hash(state);
        }
    }
}

fn rows_equal_on(
    left: &Dataset,
    right: &Dataset,
    lr: usize,
    rr: usize,
    shared_cols: &[(usize, usize)],
    tolerance: f64,
) -> bool {
    shared_cols
        .iter()
        .all(|&(lc, rc)| cells_equal(&left.columns[lc][lr], &right.columns[rc][rr], tolerance))
}

fn row_similarity_on(
    left: &Dataset,
    right: &Dataset,
    lr: usize,
    rr: usize,
    shared_cols: &[(usize, usize)],
    tolerance: f64,
) -> usize {
    shared_cols
        .iter()
        .filter(|&&(lc, rc)| cells_equal(&left.columns[lc][lr], &right.columns[rc][rr], tolerance))
        .count()
}

fn assign_canonical_row_ids(
    left: &Dataset,
    right: &Dataset,
    shared_cols: &[(usize, usize)],
    left_range: Range<usize>,
    right_range: Range<usize>,
) -> (Vec<u32>, Vec<u32>) {
    // Both aligners only compare left IDs with right IDs. Unmatched right rows
    // need no dictionary entries, and RowKey checks equality on hash collisions.
    let (lc, rc): (Vec<_>, Vec<_>) = shared_cols.iter().copied().unzip();
    let mut ids = HashMap::with_capacity(left_range.len());
    let left_ids = left_range.map(|row| {
        let next = ids.len() as u32;
        *ids.entry(RowKey { data: left, columns: &lc, row }).or_insert(next)
    }).collect();
    let right_ids = right_range.map(|row| {
        ids.get(&RowKey { data: right, columns: &rc, row }).copied().unwrap_or(u32::MAX)
    }).collect();
    (left_ids, right_ids)
}

fn patience_anchors(
    left_ids: &[u32],
    right_ids: &[u32],
    l_range: Range<usize>,
    r_range: Range<usize>,
) -> Vec<(usize, usize)> {
    let mut left_pos: HashMap<u32, Option<usize>> = HashMap::new();
    for li in l_range {
        let id = left_ids[li];
        left_pos
            .entry(id)
            .and_modify(|slot| *slot = None)
            .or_insert(Some(li));
    }

    let mut right_pos: HashMap<u32, Option<usize>> = HashMap::new();
    for ri in r_range {
        let id = right_ids[ri];
        if matches!(left_pos.get(&id), Some(Some(_))) {
            right_pos
                .entry(id)
                .and_modify(|slot| *slot = None)
                .or_insert(Some(ri));
        }
    }

    let mut pairs: Vec<(usize, usize)> = right_pos
        .into_iter()
        .filter_map(|(id, r_opt)| {
            let ri = r_opt?;
            let li = (*left_pos.get(&id)?)?;
            Some((li, ri))
        })
        .collect();
    if pairs.is_empty() {
        return Vec::new();
    }
    pairs.sort_unstable_by_key(|&(li, _)| li);

    // Longest Increasing Subsequence on right index in O(K log K).
    let k = pairs.len();
    let mut tails: Vec<usize> = Vec::with_capacity(k);
    let mut prev: Vec<Option<usize>> = vec![None; k];
    for i in 0..k {
        let r = pairs[i].1;
        let pos = tails.partition_point(|&idx| pairs[idx].1 < r);
        if pos > 0 {
            prev[i] = Some(tails[pos - 1]);
        }
        if pos == tails.len() {
            tails.push(i);
        } else {
            tails[pos] = i;
        }
    }

    let mut anchors = Vec::with_capacity(tails.len());
    let mut cur = tails.last().copied();
    while let Some(idx) = cur {
        anchors.push(pairs[idx]);
        cur = prev[idx];
    }
    anchors.reverse();
    anchors
}

fn myers_matches(
    l_range: Range<usize>,
    r_range: Range<usize>,
    max_d: usize,
    eq: &impl Fn(usize, usize) -> bool,
) -> Vec<(usize, usize)> {
    let l0 = l_range.start;
    let r0 = r_range.start;
    let l_len = l_range.len();
    let r_len = r_range.len();
    if l_len == 0 || r_len == 0 {
        return Vec::new();
    }
    let limit = max_d.min(l_len + r_len);
    let offset = limit;
    let mut v = vec![0usize; 2 * limit + 1];
    let mut trace: Vec<Vec<usize>> = Vec::new();
    let mut found_d: Option<usize> = None;

    'outer: for d in 0..=limit {
        if d > 0 {
            let prev_len = d - 1;
            trace.push(v[offset - prev_len..=offset + prev_len].to_vec());
        } else {
            trace.push(Vec::new());
        }
        let d_i = d as isize;
        let mut k = -d_i;
        while k <= d_i {
            let k_idx = (offset as isize + k) as usize;
            let mut x = if d == 0 {
                0
            } else if k == -d_i || (k != d_i && v[k_idx - 1] < v[k_idx + 1]) {
                v[k_idx + 1]
            } else {
                v[k_idx - 1] + 1
            };
            let mut y = (x as isize - k) as usize;
            while x < l_len && y < r_len && eq(l0 + x, r0 + y) {
                x += 1;
                y += 1;
            }
            v[k_idx] = x;
            if x >= l_len && y >= r_len {
                found_d = Some(d);
                break 'outer;
            }
            k += 2;
        }
    }

    let Some(found_d) = found_d else {
        return Vec::new();
    };

    let mut matches = Vec::new();
    let mut x = l_len;
    let mut y = r_len;
    for d in (1..=found_d).rev() {
        let v_prev = &trace[d];
        let prev_center = (d - 1) as isize;
        let d_i = d as isize;
        let k = x as isize - y as isize;
        let prev_k = if k == -d_i
            || (k != d_i
                && v_prev[(k - 1 + prev_center) as usize]
                    < v_prev[(k + 1 + prev_center) as usize])
        {
            k + 1
        } else {
            k - 1
        };
        let prev_x = v_prev[(prev_k + prev_center) as usize];
        let prev_y = (prev_x as isize - prev_k) as usize;
        while x > prev_x && y > prev_y {
            x -= 1;
            y -= 1;
            matches.push((l0 + x, r0 + y));
        }
        x = prev_x;
        y = prev_y;
    }
    while x > 0 && y > 0 {
        x -= 1;
        y -= 1;
        matches.push((l0 + x, r0 + y));
    }
    matches.reverse();
    matches
}

fn pair_unmatched_hunk(
    left: &Dataset,
    right: &Dataset,
    shared_cols: &[(usize, usize)],
    tolerance: f64,
    l_range: Range<usize>,
    r_range: Range<usize>,
    out: &mut Vec<AlignedRow>,
) {
    let l0 = l_range.start;
    let r0 = r_range.start;
    let m = l_range.len();
    let n = r_range.len();

    if m == 0 {
        for r in r_range {
            out.push(AlignedRow {
                left: None,
                right: Some(r),
                diff: RowDiff::RightOnly,
            });
        }
        return;
    }
    if n == 0 {
        for l in l_range {
            out.push(AlignedRow {
                left: Some(l),
                right: None,
                diff: RowDiff::LeftOnly,
            });
        }
        return;
    }
    // Exhausting the Myers budget does not imply every fallback pair differs.
    let paired = |lr, rr| AlignedRow {
        left: Some(lr),
        right: Some(rr),
        diff: if rows_equal_on(left, right, lr, rr, shared_cols, tolerance) {
            RowDiff::Same
        } else {
            RowDiff::Changed
        },
    };
    if m == n || m.saturating_mul(n) > 4096 {
        let common = m.min(n);
        for i in 0..common {
            out.push(paired(l0 + i, r0 + i));
        }
        for i in common..m {
            out.push(AlignedRow {
                left: Some(l0 + i),
                right: None,
                diff: RowDiff::LeftOnly,
            });
        }
        for j in common..n {
            out.push(AlignedRow {
                left: None,
                right: Some(r0 + j),
                diff: RowDiff::RightOnly,
            });
        }
        return;
    }

    let neg_inf = i64::MIN / 4;
    let cols = n + 1;
    let mut dp = vec![neg_inf; (m + 1) * cols];
    if m > n {
        // Every right row pairs with one left row; m - n left rows become LeftOnly.
        for i in 0..=m {
            dp[i * cols + n] = 0;
        }
        for i in (0..m).rev() {
            for j in (0..n).rev() {
                if m - i < n - j {
                    continue;
                }
                let sim = row_similarity_on(left, right, l0 + i, r0 + j, shared_cols, tolerance) as i64;
                let pair_score = sim + dp[(i + 1) * cols + (j + 1)];
                let skip_score = if m - (i + 1) >= n - j {
                    dp[(i + 1) * cols + j]
                } else {
                    neg_inf
                };
                dp[i * cols + j] = pair_score.max(skip_score);
            }
        }
        let mut i = 0;
        let mut j = 0;
        while i < m && j < n {
            let sim = row_similarity_on(left, right, l0 + i, r0 + j, shared_cols, tolerance) as i64;
            let pair_score = sim + dp[(i + 1) * cols + (j + 1)];
            let skip_score = if m - (i + 1) >= n - j {
                dp[(i + 1) * cols + j]
            } else {
                neg_inf
            };
            if pair_score >= skip_score {
                out.push(paired(l0 + i, r0 + j));
                i += 1;
                j += 1;
            } else {
                out.push(AlignedRow {
                    left: Some(l0 + i),
                    right: None,
                    diff: RowDiff::LeftOnly,
                });
                i += 1;
            }
        }
        while i < m {
            out.push(AlignedRow {
                left: Some(l0 + i),
                right: None,
                diff: RowDiff::LeftOnly,
            });
            i += 1;
        }
    } else {
        // n > m: every left row pairs with one right row; n - m right rows become RightOnly.
        for j in 0..=n {
            dp[m * cols + j] = 0;
        }
        for i in (0..m).rev() {
            for j in (0..n).rev() {
                if n - j < m - i {
                    continue;
                }
                let sim = row_similarity_on(left, right, l0 + i, r0 + j, shared_cols, tolerance) as i64;
                let pair_score = sim + dp[(i + 1) * cols + (j + 1)];
                let skip_score = if n - (j + 1) >= m - i {
                    dp[i * cols + (j + 1)]
                } else {
                    neg_inf
                };
                dp[i * cols + j] = pair_score.max(skip_score);
            }
        }
        let mut i = 0;
        let mut j = 0;
        while i < m && j < n {
            let sim = row_similarity_on(left, right, l0 + i, r0 + j, shared_cols, tolerance) as i64;
            let pair_score = sim + dp[(i + 1) * cols + (j + 1)];
            let skip_score = if n - (j + 1) >= m - i {
                dp[i * cols + (j + 1)]
            } else {
                neg_inf
            };
            if pair_score >= skip_score {
                out.push(paired(l0 + i, r0 + j));
                i += 1;
                j += 1;
            } else {
                out.push(AlignedRow {
                    left: None,
                    right: Some(r0 + j),
                    diff: RowDiff::RightOnly,
                });
                j += 1;
            }
        }
        while j < n {
            out.push(AlignedRow {
                left: None,
                right: Some(r0 + j),
                diff: RowDiff::RightOnly,
            });
            j += 1;
        }
    }
}

fn align_rows(
    left: &Dataset,
    right: &Dataset,
    shared_cols: &[(usize, usize)],
    tolerance: f64,
) -> Vec<AlignedRow> {
    if left.rows == 0 {
        return (0..right.rows)
            .map(|r| AlignedRow {
                left: None,
                right: Some(r),
                diff: RowDiff::RightOnly,
            })
            .collect();
    }
    if right.rows == 0 {
        return (0..left.rows)
            .map(|l| AlignedRow {
                left: Some(l),
                right: None,
                diff: RowDiff::LeftOnly,
            })
            .collect();
    }
    if shared_cols.is_empty() {
        let common = left.rows.min(right.rows);
        let mut out = Vec::with_capacity(left.rows.max(right.rows));
        for i in 0..common {
            out.push(AlignedRow {
                left: Some(i),
                right: Some(i),
                diff: RowDiff::Same,
            });
        }
        for l in common..left.rows {
            out.push(AlignedRow {
                left: Some(l),
                right: None,
                diff: RowDiff::LeftOnly,
            });
        }
        for r in common..right.rows {
            out.push(AlignedRow {
                left: None,
                right: Some(r),
                diff: RowDiff::RightOnly,
            });
        }
        return out;
    }

    // Strip matching ends before allocating hash buckets or queuing individual rows.
    let common = left.rows.min(right.rows);
    let prefix = (0..common)
        .take_while(|&i| rows_equal_on(left, right, i, i, shared_cols, tolerance))
        .count();
    let suffix = (0..common - prefix)
        .take_while(|&i| rows_equal_on(left, right, left.rows - 1 - i, right.rows - 1 - i, shared_cols, tolerance))
        .count();
    let left_end = left.rows - suffix;
    let right_end = right.rows - suffix;
    let ids = (tolerance == 0.0 && prefix < left_end && prefix < right_end
        && left_end - prefix <= u32::MAX as usize)
        .then(|| assign_canonical_row_ids(left, right, shared_cols, prefix..left_end, prefix..right_end));
    let eq = |lr: usize, rr: usize| -> bool {
        if let Some((left_ids, right_ids)) = &ids {
            left_ids[lr - prefix] == right_ids[rr - prefix]
        } else {
            rows_equal_on(left, right, lr, rr, shared_cols, tolerance)
        }
    };

    enum Work {
        Range(Range<usize>, Range<usize>, bool),
        Same(usize, usize),
        Hunk(Range<usize>, Range<usize>),
    }

    let mut stack = vec![Work::Range(prefix..left_end, prefix..right_end, true)];
    let mut out = Vec::with_capacity(left.rows.max(right.rows));
    out.extend((0..prefix).map(|i| AlignedRow {
        left: Some(i), right: Some(i), diff: RowDiff::Same,
    }));

    while let Some(item) = stack.pop() {
        match item {
            Work::Same(lr, rr) => out.push(AlignedRow {
                left: Some(lr),
                right: Some(rr),
                diff: RowDiff::Same,
            }),
            Work::Hunk(l_range, r_range) => {
                pair_unmatched_hunk(left, right, shared_cols, tolerance, l_range, r_range, &mut out);
            }
            Work::Range(mut l_range, mut r_range, try_patience) => {
                // Strip common prefix.
                while l_range.start < l_range.end
                    && r_range.start < r_range.end
                    && eq(l_range.start, r_range.start)
                {
                    out.push(AlignedRow {
                        left: Some(l_range.start),
                        right: Some(r_range.start),
                        diff: RowDiff::Same,
                    });
                    l_range.start += 1;
                    r_range.start += 1;
                }

                // Strip common suffix (push onto stack in reverse so it emits after the middle).
                let mut suffix_count = 0usize;
                while l_range.start < l_range.end
                    && r_range.start < r_range.end
                    && eq(l_range.end - 1, r_range.end - 1)
                {
                    l_range.end -= 1;
                    r_range.end -= 1;
                    suffix_count += 1;
                }
                for offset in (0..suffix_count).rev() {
                    stack.push(Work::Same(l_range.end + offset, r_range.end + offset));
                }

                if l_range.is_empty() || r_range.is_empty() {
                    if !l_range.is_empty() || !r_range.is_empty() {
                        stack.push(Work::Hunk(l_range, r_range));
                    }
                    continue;
                }

                if try_patience && let Some((left_ids, right_ids)) = &ids {
                    if right_ids[r_range.start - prefix..r_range.end - prefix].iter().all(|&id| id == u32::MAX) {
                        stack.push(Work::Hunk(l_range, r_range));
                        continue;
                    }
                    let anchors = patience_anchors(
                        left_ids, right_ids,
                        l_range.start - prefix..l_range.end - prefix,
                        r_range.start - prefix..r_range.end - prefix,
                    );
                    if !anchors.is_empty() {
                        let mut l_end = l_range.end;
                        let mut r_end = r_range.end;
                        for &(al, ar) in anchors.iter().rev() {
                            let (al, ar) = (al + prefix, ar + prefix);
                            if al + 1 < l_end || ar + 1 < r_end {
                                stack.push(Work::Range((al + 1)..l_end, (ar + 1)..r_end, true));
                            }
                            stack.push(Work::Same(al, ar));
                            l_end = al;
                            r_end = ar;
                        }
                        if l_range.start < l_end || r_range.start < r_end {
                            stack.push(Work::Range(l_range.start..l_end, r_range.start..r_end, true));
                        }
                        continue;
                    }
                }

                let max_d = if ids.is_some() { 1024 } else { 512 };
                let matches = myers_matches(l_range.clone(), r_range.clone(), max_d, &eq);
                if matches.is_empty() {
                    stack.push(Work::Hunk(l_range, r_range));
                } else {
                    let mut l_end = l_range.end;
                    let mut r_end = r_range.end;
                    for &(ml, mr) in matches.iter().rev() {
                        if ml + 1 < l_end || mr + 1 < r_end {
                            stack.push(Work::Hunk((ml + 1)..l_end, (mr + 1)..r_end));
                        }
                        stack.push(Work::Same(ml, mr));
                        l_end = ml;
                        r_end = mr;
                    }
                    if l_range.start < l_end || r_range.start < r_end {
                        stack.push(Work::Hunk(l_range.start..l_end, r_range.start..r_end));
                    }
                }
            }
        }
    }

    out.extend((0..suffix).map(|i| AlignedRow {
        left: Some(left_end + i), right: Some(right_end + i), diff: RowDiff::Same,
    }));
    out
}

fn parse_numeric_tolerance(raw: &str) -> Result<f64, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(0.0);
    }
    let value = trimmed
        .parse::<f64>()
        .map_err(|_| "请输入有效数字（如 0.000001 或 1e-6）")?;
    if !value.is_finite() {
        return Err("精度必须是有限数值");
    }
    if value < 0.0 {
        return Err("精度不能为负数");
    }
    Ok(value)
}

fn cells_equal(left: &Cell, right: &Cell, tolerance: f64) -> bool {
    match (left, right) {
        (Cell::Number(a), Cell::Number(b)) => {
            a == b || (tolerance > 0.0 && a.is_finite() && b.is_finite() && (a - b).abs() < tolerance)
        }
        _ => left == right,
    }
}

fn metadata_time(time: SystemTime) -> String {
    let nanos = match time.duration_since(SystemTime::UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i128,
        Err(e) => -(e.duration().as_nanos() as i128),
    };
    let sas_seconds = nanos.div_euclid(1_000_000_000) + sas7bdat::SasDateTime::SECONDS_SAS_TO_UNIX as i128;
    let fraction = nanos.rem_euclid(1_000_000_000);
    let Some(mut text) = SasFormat::from_parts(Some("E8601DT"), 19, 0)
        .and_then(|fmt| fmt.format_number(sas_seconds as f64)) else {
        return format!("Unix ns: {nanos}");
    };
    if fraction != 0 {
        let _ = write!(text, ".{fraction:09}");
    }
    text.push('Z');
    text
}

struct Property {
    label: &'static str,
    values: [Option<String>; 2],
}

impl Property {
    fn new<T>(label: &'static str, sides: [Option<&T>; 2], get: impl Fn(&T) -> Option<String>) -> Self {
        Self { label, values: sides.map(|side| side.and_then(&get)) }
    }

    fn differs(&self) -> bool {
        self.values[0] != self.values[1]
    }

    fn matches(&self, needle: &str) -> bool {
        self.label.to_lowercase().contains(needle)
            || self.values.iter().flatten().any(|v| v.to_lowercase().contains(needle))
    }
}

struct VariableProperties {
    name: String,
    present: [bool; 2],
    fields: Vec<Property>,
}

impl VariableProperties {
    fn new(name: &str, sides: [Option<&ColumnMeta>; 2]) -> Self {
        let fields = vec![
            Property::new("变量名", sides, |c| Some(c.name.clone())),
            Property::new("位置", sides, |c| Some((c.index + 1).to_string())),
            Property::new("类型", sides, |c| Some(if c.logical_type.is_numeric() { "数值型" } else { "字符型" }.into())),
            Property::new("长度（字节）", sides, |c| Some(c.physical_width.to_string())),
            Property::new("标签", sides, |c| c.label.clone()),
            // Keep character and custom formats even when the value formatter cannot render them.
            Property::new("格式", sides, |c| c.format_spec().map(|spec| {
                if c.format_digits == 0 { format!("{spec}.") } else { spec }
            })),
            Property::new("格式宽度 / 小数位", sides, |c| {
                (c.format_width != 0 || c.format_digits != 0).then(|| format!("{} / {}", c.format_width, c.format_digits))
            }),
            Property::new("偏移（字节）", sides, |c| Some(c.offset.to_string())),
        ];
        Self { name: name.to_owned(), present: sides.map(|s| s.is_some()), fields }
    }

    fn differs(&self) -> bool {
        self.present[0] != self.present[1] || self.fields.iter().any(Property::differs)
    }
}

struct MetadataReport {
    present: [bool; 2],
    dataset: Vec<Property>,
    variables: Vec<VariableProperties>,
    changed_fields: usize,
    changed_variables: usize,
}

impl MetadataReport {
    fn new(left: &Dataset, right: &Dataset, columns: &[AlignedColumn]) -> Self {
        use sas7bdat::{CompressionKind, Endianness};
        let sides = [left.metadata.as_ref(), right.metadata.as_ref()];
        let present = sides.map(|s| s.is_some());
        let loaded = [left, right].map(|d| d.metadata.as_ref().map(|_| d));
        let dataset = vec![
            Property::new("数据集名称", sides, |m| m.table_name.clone()),
            Property::new("数据集标签", sides, |m| m.file_label.clone()),
            Property::new("编码", sides, |m| m.encoding.clone()),
            Property::new("变量数", loaded, |d| Some(d.names.len().to_string())),
            Property::new("实际读取行数", loaded, |d| Some(d.rows.to_string())),
            Property::new("文件头行数（含删除）", sides, |m| Some(m.row_count.to_string())),
            Property::new("已删除行数", sides, |m| Some(m.deleted_row_count.to_string())),
            Property::new("行长（字节）", sides, |m| Some(m.row_len.to_string())),
            Property::new("压缩方式", sides, |m| Some(match m.compression {
                CompressionKind::None => "无",
                CompressionKind::Row => "行压缩 (SASYZCRL)",
                CompressionKind::Binary => "二进制 (SASYZCR2)",
                CompressionKind::Unknown => "未知",
            }.into())),
            Property::new("字节序", sides, |m| Some(match m.endianness {
                Endianness::Little => "小端", Endianness::Big => "大端",
            }.into())),
            Property::new("页大小（字节）", sides, |m| Some(m.page_size.to_string())),
            Property::new("页数", sides, |m| Some(m.page_count.to_string())),
            Property::new("创建时间", sides, |m| m.created_at.map(metadata_time)),
            Property::new("修改时间", sides, |m| m.modified_at.map(metadata_time)),
        ];
        let variables: Vec<_> = columns.iter().filter_map(|col| {
            let pair = [col.left.and_then(|i| left.variables.get(i)), col.right.and_then(|i| right.variables.get(i))];
            pair.iter().any(Option::is_some).then(|| VariableProperties::new(&col.name, pair))
        }).collect();
        let (changed_fields, changed_variables) = if present == [true, true] {
            (dataset.iter().filter(|p| p.differs()).count(), variables.iter().filter(|v| v.differs()).count())
        } else {
            (0, 0)
        };
        Self { present, dataset, variables, changed_fields, changed_variables }
    }

    fn has_changes(&self) -> bool {
        self.changed_fields > 0 || self.changed_variables > 0
    }
}

// Use borrowed, typed cells, never formatted or concatenated strings, for exact keys.
struct RowKey<'a> {
    data: &'a Dataset,
    columns: &'a [usize],
    row: usize,
}

impl RowKey<'_> {
    fn cells(&self) -> impl Iterator<Item = &Cell> {
        self.columns.iter().map(|&col| &self.data.columns[col][self.row])
    }

    fn has_missing(&self) -> bool {
        self.cells().any(|cell| match cell {
            Cell::Missing(_) => true,
            Cell::Text(text) => text.is_empty(),
            Cell::Bytes(bytes) => bytes.is_empty(),
            Cell::Number(_) => false,
        })
    }
}

impl std::hash::Hash for RowKey<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        for cell in self.cells() {
            hash_cell(cell, state);
        }
    }
}

impl PartialEq for RowKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cells().eq(other.cells())
    }
}

// Cell::number normalizes every NaN to a tagged or ordinary SAS missing value.
impl Eq for RowKey<'_> {}

#[derive(Default)]
struct KeyGroup {
    first_left: Option<usize>,
    extra_left: VecDeque<usize>,
    right_count: usize,
}

#[derive(Clone, Default)]
struct KeyReport {
    unavailable: Vec<String>,
    duplicate_groups: [usize; 2],
    first_repeat: [Option<usize>; 2],
    missing_rows: [usize; 2],
}

impl KeyReport {
    fn record_repeat(&mut self, side: usize, row: usize) {
        self.duplicate_groups[side] += 1;
        self.first_repeat[side].get_or_insert(row + 1);
    }

    fn warning(&self) -> Option<String> {
        if !self.unavailable.is_empty() {
            return Some(format!("主键列缺失：{}，已改用自动对齐", self.unavailable.join(" + ")));
        }
        let mut parts = Vec::new();
        let [left, right] = self.duplicate_groups;
        if left + right > 0 {
            parts.push(format!("重复键：左 {left} 组 / 右 {right} 组，按出现顺序配对"));
        }
        let [left, right] = self.missing_rows;
        if left + right > 0 {
            parts.push(format!("含缺失键：左 {left} 行 / 右 {right} 行"));
        }
        (!parts.is_empty()).then(|| parts.join(" · "))
    }
}

fn align_by_key(
    left: &Dataset,
    right: &Dataset,
    keys: &[(usize, usize)],
    report: &mut KeyReport,
) -> Vec<AlignedRow> {
    let (lc, rc): (Vec<_>, Vec<_>) = keys.iter().copied().unzip();
    let mut groups = HashMap::<RowKey<'_>, KeyGroup>::with_capacity(left.rows.max(right.rows));
    let mut rows = Vec::with_capacity(left.rows.max(right.rows));
    for row in 0..left.rows {
        let key = RowKey { data: left, columns: &lc, row };
        report.missing_rows[0] += usize::from(key.has_missing());
        let group = groups.entry(key).or_default();
        if group.first_left.is_none() {
            group.first_left = Some(row);
        } else {
            if group.extra_left.is_empty() {
                report.record_repeat(0, row);
            }
            group.extra_left.push_back(row);
        }
        rows.push(AlignedRow { left: Some(row), right: None, diff: RowDiff::LeftOnly });
    }
    // Preserve left order and append unmatched right rows in their source order.
    for row in 0..right.rows {
        let key = RowKey { data: right, columns: &rc, row };
        report.missing_rows[1] += usize::from(key.has_missing());
        let group = groups.entry(key).or_default();
        group.right_count += 1;
        if group.right_count == 2 {
            report.record_repeat(1, row);
        }
        if let Some(lr) = group.first_left.take().or_else(|| group.extra_left.pop_front()) {
            rows[lr].right = Some(row);
        } else {
            rows.push(AlignedRow { left: None, right: Some(row), diff: RowDiff::RightOnly });
        }
    }
    rows
}

// Searches share immutable cell buffers and the alignment with the UI.
#[derive(Clone)]
struct DiffData {
    left: Arc<Dataset>,
    right: Arc<Dataset>,
    columns: Vec<AlignedColumn>,
    col_index_by_upper: HashMap<String, usize>,
    hidden_columns: HashSet<String>,
    keys: Vec<String>,
    key_report: KeyReport,
    properties: Arc<MetadataReport>,
    aligned_rows: Arc<Vec<AlignedRow>>,
    numeric_tolerance: f64,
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
    #[cfg(test)]
    fn build(left: Dataset, right: Dataset) -> Self {
        Self::build_with_tolerance(left, right, 0.0)
    }

    #[cfg(test)]
    fn build_with_tolerance(left: Dataset, right: Dataset, tolerance: f64) -> Self {
        Self::build_visible(left, right, tolerance, HashSet::new())
    }

    #[cfg(test)]
    fn build_visible(left: Dataset, right: Dataset, tolerance: f64, hidden: HashSet<String>) -> Self {
        Self::build_configured(left, right, tolerance, hidden, Vec::new())
    }

    fn build_configured(
        left: Dataset, right: Dataset, tolerance: f64, mut hidden: HashSet<String>, keys: Vec<String>,
    ) -> Self {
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

        let col_index_by_upper: HashMap<String, usize> = columns
            .iter()
            .enumerate()
            .map(|(index, column)| (column.name.to_ascii_uppercase(), index))
            .collect();

        hidden.retain(|name| col_index_by_upper.contains_key(name));
        let properties = Arc::new(MetadataReport::new(&left, &right, &columns));
        let mut data = Self {
            properties,
            left: Arc::new(left),
            right: Arc::new(right),
            columns,
            col_index_by_upper,
            hidden_columns: hidden,
            keys,
            key_report: KeyReport::default(),
            aligned_rows: Arc::default(),
            numeric_tolerance: tolerance.max(0.0),
            diff_count: 0,
            changed_cells: 0,
            left_only_rows: 0,
            right_only_rows: 0,
            changed_rows: 0,
            left_only_cols: 0,
            right_only_cols: 0,
            changed_cols: 0,
        };
        data.align_keys();
        data.recompute_diffs();
        data
    }

    fn shared_column(&self, upper: &str) -> Option<(usize, usize)> {
        let column = &self.columns[*self.col_index_by_upper.get(upper)?];
        Some((column.left?, column.right?))
    }

    fn align_keys(&mut self) {
        self.key_report = KeyReport::default();
        if self.keys.is_empty() {
            return;
        }
        let mut pairs = Vec::with_capacity(self.keys.len());
        for name in &self.keys {
            if let Some(pair) = self.shared_column(name) {
                pairs.push(pair);
            } else {
                self.key_report.unavailable.push(name.clone());
            }
        }
        // Never silently weaken a composite key when a refresh drops a column.
        if self.key_report.unavailable.is_empty() {
            self.aligned_rows = Arc::new(align_by_key(&self.left, &self.right, &pairs, &mut self.key_report));
        }
    }

    fn is_column_hidden(&self, col_idx: usize) -> bool {
        self.columns
            .get(col_idx)
            .is_some_and(|c| self.hidden_columns.contains(&c.name.to_ascii_uppercase()))
    }

    fn is_upper_hidden(&self, upper: &str) -> bool {
        self.hidden_columns.contains(upper)
    }

    fn hidden_column_count(&self) -> usize {
        self.hidden_columns.len()
    }

    fn visible_column_count(&self) -> usize {
        self.columns.len().saturating_sub(self.hidden_columns.len())
    }

    fn has_visible_shared_columns(&self) -> bool {
        self.visible_column_count() > self.left_only_cols + self.right_only_cols
    }

    fn agreement_label(&self) -> Option<&'static str> {
        if !self.has_visible_shared_columns()
            || self.diff_count != 0
            || self.left_only_cols != 0
            || self.right_only_cols != 0
            || self.left_only_rows != 0
            || self.right_only_rows != 0
        {
            return None;
        }
        Some(match (self.hidden_column_count() > 0, self.numeric_tolerance > 0.0) {
            (true, true) => "可见列在数值容差内一致",
            (true, false) => "可见列一致",
            (false, true) => "数值容差内一致",
            (false, false) if self.properties.has_changes() || !self.keys.is_empty() => "数据值一致",
            (false, false) => "完全一致",
        })
    }

    fn set_column_hidden(&mut self, upper: &str, hidden: bool) -> bool {
        if !self.col_index_by_upper.contains_key(upper) {
            return false;
        }
        let changed = if hidden {
            self.hidden_columns.insert(upper.to_owned())
        } else {
            self.hidden_columns.remove(upper)
        };
        if changed {
            self.recompute_diffs();
        }
        changed
    }

    fn configure(&mut self, mut hidden: HashSet<String>, keys: Vec<String>) {
        hidden.retain(|upper| self.col_index_by_upper.contains_key(upper));
        if self.hidden_columns == hidden && self.keys == keys {
            return;
        }
        self.hidden_columns = hidden;
        if self.keys != keys {
            self.keys = keys;
            self.align_keys();
        }
        self.recompute_diffs();
    }

    fn show_all_columns(&mut self) -> bool {
        if self.hidden_columns.is_empty() {
            return false;
        }
        self.hidden_columns.clear();
        self.recompute_diffs();
        true
    }

    fn set_tolerance(&mut self, tolerance: f64) {
        let tolerance = tolerance.max(0.0);
        if (self.numeric_tolerance - tolerance).abs() == 0.0 && self.numeric_tolerance.to_bits() == tolerance.to_bits() {
            return;
        }
        self.numeric_tolerance = tolerance;
        self.recompute_diffs();
    }

    fn recompute_diffs(&mut self) {
        let tolerance = self.numeric_tolerance;
        let shared_visible_cols: Vec<(usize, usize)> = self
            .columns
            .iter()
            .filter_map(|column| {
                if self.hidden_columns.contains(&column.name.to_ascii_uppercase()) {
                    return None;
                }
                match (column.left, column.right) {
                    (Some(lc), Some(rc)) => Some((lc, rc)),
                    _ => None,
                }
            })
            .collect();

        if self.keys.is_empty() || !self.key_report.unavailable.is_empty() {
            self.aligned_rows = Arc::new(align_rows(&self.left, &self.right, &shared_visible_cols, tolerance));
        } else {
            // Pairing by key is invariant under changes to tolerance and column visibility.
            for row in Arc::make_mut(&mut self.aligned_rows) {
                if let (Some(lr), Some(rr)) = (row.left, row.right) {
                    row.diff = if rows_equal_on(&self.left, &self.right, lr, rr, &shared_visible_cols, tolerance) {
                        RowDiff::Same
                    } else {
                        RowDiff::Changed
                    };
                }
            }
        }

        let mut left_only_rows = 0;
        let mut right_only_rows = 0;
        let mut changed_pairs = Vec::new();
        for row in self.aligned_rows.iter() {
            match row.diff {
                RowDiff::LeftOnly => left_only_rows += 1,
                RowDiff::RightOnly => right_only_rows += 1,
                RowDiff::Changed => changed_pairs.push((row.left.unwrap(), row.right.unwrap())),
                RowDiff::Same => {}
            }
        }

        let mut diff_count = 0;
        let mut changed_cells = 0;
        let mut left_only_cols = 0;
        let mut right_only_cols = 0;
        let mut changed_cols = 0;

        for column in &mut self.columns {
            if self.hidden_columns.contains(&column.name.to_ascii_uppercase()) {
                column.diff = ColumnDiff::Same;
                column.changed_cells = 0;
                continue;
            }
            match (column.left, column.right) {
                (Some(left_ix), Some(right_ix)) => {
                    let left_col = &self.left.columns[left_ix];
                    let right_col = &self.right.columns[right_ix];
                    // Alignment has already verified every common cell in Same rows.
                    let changed_on_common = changed_pairs.iter()
                        .filter(|&&(lr, rr)| !cells_equal(&left_col[lr], &right_col[rr], tolerance))
                        .count();
                    column.changed_cells = changed_on_common;
                    column.diff = if changed_on_common > 0 {
                        changed_cols += 1;
                        ColumnDiff::Changed
                    } else {
                        ColumnDiff::Same
                    };
                    changed_cells += changed_on_common;
                    diff_count += changed_on_common + left_only_rows + right_only_rows;
                }
                (Some(_), None) => {
                    column.diff = ColumnDiff::LeftOnly;
                    column.changed_cells = self.left.rows;
                    left_only_cols += 1;
                    diff_count += self.left.rows;
                }
                (None, Some(_)) => {
                    column.diff = ColumnDiff::RightOnly;
                    column.changed_cells = self.right.rows;
                    right_only_cols += 1;
                    diff_count += self.right.rows;
                }
                (None, None) => {
                    column.diff = ColumnDiff::Same;
                    column.changed_cells = 0;
                }
            }
        }

        self.diff_count = diff_count;
        self.changed_cells = changed_cells;
        self.left_only_rows = left_only_rows;
        self.right_only_rows = right_only_rows;
        self.changed_rows = changed_pairs.len();
        self.left_only_cols = left_only_cols;
        self.right_only_cols = right_only_cols;
        self.changed_cols = changed_cols;
    }

    fn rows(&self) -> usize {
        self.aligned_rows.len()
    }

    fn row_diff(&self, row: usize) -> RowDiff {
        self.aligned_rows.get(row).map_or(RowDiff::Same, |r| r.diff)
    }

    fn row_gutter_label(&self, row: usize) -> String {
        match self.aligned_rows.get(row) {
            Some(AlignedRow { left: Some(l), right: Some(r), .. }) if l == r => (l + 1).to_string(),
            Some(AlignedRow { left: Some(l), right: Some(r), .. }) => format!("{}/{}", l + 1, r + 1),
            Some(AlignedRow { left: Some(l), right: None, .. }) => (l + 1).to_string(),
            Some(AlignedRow { left: None, right: Some(r), .. }) => (r + 1).to_string(),
            _ => (row + 1).to_string(),
        }
    }

    fn row_side_gutter_label(&self, row: usize, pane: GridPane) -> Option<String> {
        match pane {
            GridPane::Unified => Some(self.row_gutter_label(row)),
            GridPane::SplitLeft => self
                .aligned_rows
                .get(row)
                .and_then(|r| r.left)
                .map(|l| (l + 1).to_string()),
            GridPane::SplitRight => self
                .aligned_rows
                .get(row)
                .and_then(|r| r.right)
                .map(|r| (r + 1).to_string()),
        }
    }

    fn row_detail_label(&self, row: usize) -> String {
        match self.aligned_rows.get(row) {
            Some(AlignedRow { left: Some(l), right: Some(r), .. }) if l == r => {
                format!("第 {} 行", l + 1)
            }
            Some(AlignedRow { left: Some(l), right: Some(r), .. }) => {
                format!("左第 {} 行 / 右第 {} 行", l + 1, r + 1)
            }
            Some(AlignedRow { left: Some(l), right: None, .. }) => format!("左第 {} 行", l + 1),
            Some(AlignedRow { left: None, right: Some(r), .. }) => format!("右第 {} 行", r + 1),
            _ => format!("第 {} 行", row + 1),
        }
    }

    fn row_status_label(&self, row: usize) -> &'static str {
        match self.row_diff(row) {
            RowDiff::Changed => "~ 变更行",
            RowDiff::LeftOnly => "- 仅左行",
            RowDiff::RightOnly => "+ 仅右行",
            RowDiff::Same if !self.has_visible_shared_columns() => "未比较行",
            RowDiff::Same => "无差异行",
        }
    }

    fn column_formats(&self, column: usize) -> (Option<&SasFormat>, Option<&SasFormat>) {
        let column = &self.columns[column];
        (
            column.left.and_then(|index| self.left.formats.get(index)).and_then(Option::as_ref),
            column.right.and_then(|index| self.right.formats.get(index)).and_then(Option::as_ref),
        )
    }

    fn format_cell_value(cell: &Cell, fmt: Option<&SasFormat>) -> String {
        match cell {
            Cell::Number(value) => fmt
                .and_then(|f| f.format_number(*value))
                .unwrap_or_else(|| value.to_string()),
            other => other.display(),
        }
    }

    fn formatted_pair(&self, row: usize, column: usize) -> (Option<String>, Option<String>) {
        self.formatted_for(row, column, self.cell_diff(row, column), None)
    }

    fn formatted_for(&self, row: usize, column: usize, diff: CellDiff, pane: Option<GridPane>)
        -> (Option<String>, Option<String>)
    {
        let (mut left, mut right) = self.cells(row, column);
        let (left_fmt, right_fmt) = self.column_formats(column);
        // Changed numbers need both formatted values to disambiguate rounding.
        if !(diff == CellDiff::Changed && matches!((left, right), (Some(Cell::Number(_)), Some(Cell::Number(_))))) {
            match pane {
                Some(GridPane::SplitLeft) => right = None,
                Some(GridPane::SplitRight) => left = None,
                Some(GridPane::Unified) if diff == CellDiff::Same => right = None,
                _ => {}
            }
        }
        let mut left_str = left.map(|cell| {
            let fmt = if diff == CellDiff::Same {
                left_fmt.or(right_fmt)
            } else {
                left_fmt
            };
            Self::format_cell_value(cell, fmt)
        });
        let mut right_str = right.map(|cell| {
            let fmt = if diff == CellDiff::Same {
                right_fmt.or(left_fmt)
            } else {
                right_fmt
            };
            Self::format_cell_value(cell, fmt)
        });
        if diff == CellDiff::Changed
            && let (Some(Cell::Number(a)), Some(Cell::Number(b))) = (left, right)
            && let (Some(ls), Some(rs)) = (&left_str, &right_str)
            && ls == rs
        {
            left_str = Some(format!("{ls} ({a})"));
            right_str = Some(format!("{rs} ({b})"));
        }
        (left_str, right_str)
    }

    fn search_sides(&self, row: usize, col: usize, needle: &str) -> (bool, bool) {
        let contains = |s: &str| {
            if s.is_ascii() && needle.len() <= 32 {
                s.as_bytes().windows(needle.len()).any(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
            } else {
                s.to_lowercase().contains(needle)
            }
        };
        // Text is already in display form. Avoid cloning it for every keystroke.
        let (left, right) = self.cells(row, col);
        if matches!(left, None | Some(Cell::Text(_))) && matches!(right, None | Some(Cell::Text(_))) {
            let matches_text = |cell: Option<&Cell>| matches!(cell, Some(Cell::Text(s)) if contains(s));
            let l = matches_text(left);
            return (l, if left == right { l } else { matches_text(right) });
        }
        if let (Some(Cell::Number(a)), Some(Cell::Number(b))) = (left, right)
            && a.to_bits() == b.to_bits()
        {
            let (lf, rf) = self.column_formats(col);
            if lf.is_none() || rf.is_none() || lf == rf {
                let hit = contains(&Self::format_cell_value(&Cell::Number(*a), lf.or(rf)));
                return (hit, hit);
            }
        }
        let (left, right) = self.formatted_pair(row, col);
        let l = left.as_deref().is_some_and(contains);
        (l, if left == right { l } else { right.as_deref().is_some_and(contains) })
    }

    fn filter_cell_value(&self, row: usize, column: usize) -> String {
        let diff = self.cell_diff(row, column);
        let (left, right) = self.formatted_pair(row, column);
        match (diff, left, right) {
            (CellDiff::Same, Some(l), _) => l,
            (CellDiff::Same, None, _) => String::new(),
            (CellDiff::LeftOnly, Some(l), _) => l,
            (CellDiff::RightOnly, _, Some(r)) => r,
            (CellDiff::Changed, Some(l), Some(r)) => format!("{l} → {r}"),
            (_, l, r) => format!(
                "{} → {}",
                l.unwrap_or_else(|| "[不存在]".into()),
                r.unwrap_or_else(|| "[不存在]".into()),
            ),
        }
    }

    fn filter_value_for_key(&self, row: usize, key: &FilterKey) -> Option<String> {
        match key {
            FilterKey::RowStatus => Some(self.row_status_label(row).to_owned()),
            FilterKey::Column(upper) => self
                .col_index_by_upper
                .get(upper)
                .map(|&idx| self.filter_cell_value(row, idx)),
        }
    }

    fn cells(&self, row: usize, column: usize) -> (Option<&Cell>, Option<&Cell>) {
        let Some(aligned) = self.aligned_rows.get(row) else {
            return (None, None);
        };
        let column = &self.columns[column];
        (
            column
                .left
                .zip(aligned.left)
                .and_then(|(col_ix, row_ix)| self.left.columns[col_ix].get(row_ix)),
            column
                .right
                .zip(aligned.right)
                .and_then(|(col_ix, row_ix)| self.right.columns[col_ix].get(row_ix)),
        )
    }

    fn cell_diff(&self, row: usize, column: usize) -> CellDiff {
        match self.cells(row, column) {
            (Some(left), Some(right)) if cells_equal(left, right, self.numeric_tolerance) => CellDiff::Same,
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
        format!("{code:02X}X")
    } else if code <= 0xFFFF {
        format!("{code:04X}X")
    } else {
        format!("{code:X}X")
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
    MissingTag {
        label: String,
        changed: bool,
    },
    CharHex {
        display: Option<String>,
        hex: String,
        changed: bool,
    },
}

fn build_detail_hex_segments(chars: &[(char, bool)]) -> Vec<DetailSegment> {
    chars
        .iter()
        .map(|&(ch, changed)| {
            let display = if is_invisible_tag_char(ch) {
                None
            } else if ch == ' ' {
                Some("␣".to_owned())
            } else {
                Some(ch.to_string())
            };
            DetailSegment::CharHex {
                display,
                hex: invisible_hex(ch),
                changed,
            }
        })
        .collect()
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

fn build_single_detail_side(
    cell: Option<&Cell>,
    fmt: Option<&SasFormat>,
    mark_all_changed: bool,
    hex_mode: bool,
) -> DetailSide {
    match cell {
        None => DetailSide {
            type_label: "不存在",
            meta_hint: None,
            segments: None,
        },
        Some(Cell::Missing(tag)) => {
            let type_label = if tag.is_some() { "特殊缺失值" } else { "缺失值" };
            let label = match tag {
                Some(t) => format!(".{t}"),
                None => ".".into(),
            };
            DetailSide {
                type_label,
                meta_hint: fmt.map(SasFormat::spec),
                segments: Some(vec![DetailSegment::MissingTag {
                    label,
                    changed: mark_all_changed,
                }]),
            }
        }
        Some(other) => {
            let (raw, type_label, meta_hint) = detail_text(other, fmt);
            let chars: Vec<_> = raw.chars().map(|ch| (ch, mark_all_changed)).collect();
            let segments = if hex_mode {
                build_detail_hex_segments(&chars)
            } else {
                build_detail_segments(&chars)
            };
            DetailSide {
                type_label,
                meta_hint,
                segments: Some(segments),
            }
        }
    }
}

fn build_detail_sides(
    left: Option<&Cell>,
    right: Option<&Cell>,
    diff: CellDiff,
    left_fmt: Option<&SasFormat>,
    right_fmt: Option<&SasFormat>,
    hex_mode: bool,
) -> (DetailSide, DetailSide) {
    if diff == CellDiff::Changed && let (Some(l), Some(r)) = (left, right) {
        if matches!(l, Cell::Missing(_)) || matches!(r, Cell::Missing(_)) {
            return (
                build_single_detail_side(Some(l), left_fmt, true, hex_mode),
                build_single_detail_side(Some(r), right_fmt, true, hex_mode),
            );
        }
        let (mut left_raw, left_type, left_meta) = detail_text(l, left_fmt);
        let (mut right_raw, right_type, right_meta) = detail_text(r, right_fmt);
        if let (Cell::Number(a), Cell::Number(b)) = (l, r) && left_raw == right_raw {
            left_raw = Cow::Owned(format!("{left_raw} ({a})"));
            right_raw = Cow::Owned(format!("{right_raw} ({b})"));
        }
        let (left_chars, right_chars) = diff_chars(&left_raw, &right_raw);
        let left_segments = if hex_mode {
            build_detail_hex_segments(&left_chars)
        } else {
            build_detail_segments(&left_chars)
        };
        let right_segments = if hex_mode {
            build_detail_hex_segments(&right_chars)
        } else {
            build_detail_segments(&right_chars)
        };
        return (
            DetailSide {
                type_label: left_type,
                meta_hint: left_meta,
                segments: Some(left_segments),
            },
            DetailSide {
                type_label: right_type,
                meta_hint: right_meta,
                segments: Some(right_segments),
            },
        );
    }
    (
        build_single_detail_side(left, left_fmt, false, hex_mode),
        build_single_detail_side(right, right_fmt, false, hex_mode),
    )
}

fn detail_text<'a>(
    cell: &'a Cell,
    fmt: Option<&SasFormat>,
) -> (Cow<'a, str>, &'static str, Option<String>) {
    match cell {
        Cell::Text(s) => (Cow::Borrowed(s), "文本", None),
        Cell::Number(v) => match fmt.and_then(|f| f.format_number(*v).map(|formatted| (f, formatted))) {
            Some((f, formatted)) => (
                Cow::Owned(formatted),
                "数值",
                Some(format!("{} · 原始 {}", f.spec(), v)),
            ),
            None => (
                Cow::Owned(v.to_string()),
                "数值",
                fmt.map(SasFormat::spec),
            ),
        },
        Cell::Bytes(_) => (Cow::Owned(cell.display()), "原始字节", None),
        Cell::Missing(_) => (Cow::Owned(cell.display()), "缺失值", fmt.map(SasFormat::spec)),
    }
}

struct DetailSide {
    type_label: &'static str,
    meta_hint: Option<String>,
    segments: Option<Vec<DetailSegment>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum FilterKey {
    RowStatus,
    Column(String),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum FilterMatchMode {
    #[default]
    Contains,
    StartsWith,
    EndsWith,
    NotContains,
    NotStartsWith,
    NotEndsWith,
}

impl FilterMatchMode {
    const ALL: [FilterMatchMode; 6] = [
        FilterMatchMode::Contains,
        FilterMatchMode::StartsWith,
        FilterMatchMode::EndsWith,
        FilterMatchMode::NotContains,
        FilterMatchMode::NotStartsWith,
        FilterMatchMode::NotEndsWith,
    ];

    fn label(self) -> &'static str {
        match self {
            FilterMatchMode::Contains => "包含",
            FilterMatchMode::StartsWith => "开头是",
            FilterMatchMode::EndsWith => "结尾是",
            FilterMatchMode::NotContains => "不包含",
            FilterMatchMode::NotStartsWith => "开头不是",
            FilterMatchMode::NotEndsWith => "结尾不是",
        }
    }

    fn matches(self, value: &str, needle: &str) -> bool {
        let value = value.to_lowercase();
        let needle = needle.to_lowercase();
        match self {
            FilterMatchMode::Contains => value.contains(&needle),
            FilterMatchMode::StartsWith => value.starts_with(&needle),
            FilterMatchMode::EndsWith => value.ends_with(&needle),
            FilterMatchMode::NotContains => !value.contains(&needle),
            FilterMatchMode::NotStartsWith => !value.starts_with(&needle),
            FilterMatchMode::NotEndsWith => !value.ends_with(&needle),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FilterOption {
    value: String,
    key: String,
    count: usize,
}

const MAX_FILTER_LIST_RENDERED: usize = 200;

struct FilterPopup {
    key: FilterKey,
    title: String,
    anchor: Point<Pixels>,
    options: Vec<FilterOption>,
    checked: HashSet<String>,
    search: String,
    match_mode: FilterMatchMode,
    search_input: Entity<InputState>,
    scroll_handle: ScrollHandle,
}

impl FilterPopup {
    fn visible_options(&self) -> Vec<&FilterOption> {
        let needle = self.search.trim();
        self.options
            .iter()
            .filter(|opt| needle.is_empty() || self.match_mode.matches(&opt.value, needle))
            .collect()
    }

    fn sort_options(&mut self, ascending: bool) {
        self.options.sort_by(|a, b| a.key.cmp(&b.key));
        if !ascending {
            self.options.reverse();
        }
    }

    fn all_visible_checked(&self) -> Option<bool> {
        let visible = self.visible_options();
        if visible.is_empty() {
            return Some(false);
        }
        let checked = visible.iter().filter(|opt| self.checked.contains(&opt.key)).count();
        if checked == visible.len() {
            Some(true)
        } else if checked == 0 {
            Some(false)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CellRect {
    start_row: usize,
    end_row: usize,
    start_col: usize,
    end_col: usize,
}

impl CellRect {
    fn single(row: usize, col: usize) -> Self {
        Self {
            start_row: row,
            end_row: row,
            start_col: col,
            end_col: col,
        }
    }

    fn from_corners(a: (usize, usize), b: (usize, usize)) -> Self {
        Self {
            start_row: a.0.min(b.0),
            end_row: a.0.max(b.0),
            start_col: a.1.min(b.1),
            end_col: a.1.max(b.1),
        }
    }

    fn contains(self, row: usize, col: usize) -> bool {
        row >= self.start_row
            && row <= self.end_row
            && col >= self.start_col
            && col <= self.end_col
    }

    fn clamped(self, rows: usize, cols: usize) -> Option<Self> {
        if rows == 0 || cols == 0 || self.start_row >= rows || self.start_col >= cols {
            return None;
        }
        Some(Self {
            start_row: self.start_row,
            end_row: self.end_row.min(rows - 1),
            start_col: self.start_col,
            end_col: self.end_col.min(cols - 1),
        })
    }

    fn area(self) -> usize {
        (self.end_row - self.start_row + 1) * (self.end_col - self.start_col + 1)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum DragMode {
    #[default]
    None,
    Cells,
    Rows,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CellSelection {
    anchor: Option<(usize, usize)>,
    focus: Option<(usize, usize)>,
    active_rect: Option<CellRect>,
    committed_rects: Vec<CellRect>,
    excluded: HashSet<(usize, usize)>,
    drag_mode: DragMode,
}

impl CellSelection {
    fn commit_active(&mut self) {
        if let Some(rect) = self.active_rect.take() {
            self.excluded.retain(|&(r, c)| !rect.contains(r, c));
            self.committed_rects.push(rect);
        }
    }

    fn is_selected(&self, row: usize, col: usize) -> bool {
        if self.active_rect.is_some_and(|r| r.contains(row, col)) {
            return true;
        }
        if self.excluded.contains(&(row, col)) {
            return false;
        }
        self.committed_rects.iter().any(|r| r.contains(row, col))
    }

    fn select_single(&mut self, row: usize, col: usize) {
        self.committed_rects.clear();
        self.excluded.clear();
        self.anchor = Some((row, col));
        self.focus = Some((row, col));
        self.active_rect = Some(CellRect::single(row, col));
        self.drag_mode = DragMode::None;
    }

    fn click_cell(&mut self, row: usize, col: usize, shift: bool, ctrl: bool) {
        if shift {
            let anchor = self.anchor.unwrap_or((row, col));
            if !ctrl {
                self.committed_rects.clear();
                self.excluded.clear();
            }
            self.anchor = Some(anchor);
            self.focus = Some((row, col));
            self.active_rect = Some(CellRect::from_corners(anchor, (row, col)));
            self.drag_mode = DragMode::Cells;
        } else if ctrl {
            self.commit_active();
            if self.is_selected(row, col) {
                self.excluded.insert((row, col));
                self.anchor = Some((row, col));
                self.focus = Some((row, col));
                self.drag_mode = DragMode::None;
            } else {
                self.excluded.remove(&(row, col));
                self.anchor = Some((row, col));
                self.focus = Some((row, col));
                self.active_rect = Some(CellRect::single(row, col));
                self.drag_mode = DragMode::Cells;
            }
        } else {
            self.committed_rects.clear();
            self.excluded.clear();
            self.anchor = Some((row, col));
            self.focus = Some((row, col));
            self.active_rect = Some(CellRect::single(row, col));
            self.drag_mode = DragMode::Cells;
        }
    }

    fn drag_to_cell(&mut self, row: usize, col: usize) -> bool {
        if self.drag_mode != DragMode::Cells || self.focus == Some((row, col)) {
            return false;
        }
        self.focus = Some((row, col));
        self.active_rect = self.anchor.map(|a| CellRect::from_corners(a, (row, col)));
        true
    }

    fn click_row(&mut self, row: usize, cols: usize, shift: bool, ctrl: bool) {
        if cols == 0 {
            return;
        }
        if shift {
            let anchor_row = self.anchor.map_or(row, |(r, _)| r);
            if !ctrl {
                self.committed_rects.clear();
                self.excluded.clear();
            }
            self.anchor = Some((anchor_row, 0));
            self.focus = Some((row, 0));
            self.active_rect = Some(CellRect::from_corners((anchor_row, 0), (row, cols - 1)));
            self.drag_mode = DragMode::Rows;
        } else if ctrl {
            self.commit_active();
            self.anchor = Some((row, 0));
            self.focus = Some((row, 0));
            self.active_rect = Some(CellRect {
                start_row: row,
                end_row: row,
                start_col: 0,
                end_col: cols - 1,
            });
            self.drag_mode = DragMode::Rows;
        } else {
            self.committed_rects.clear();
            self.excluded.clear();
            self.anchor = Some((row, 0));
            self.focus = Some((row, 0));
            self.active_rect = Some(CellRect {
                start_row: row,
                end_row: row,
                start_col: 0,
                end_col: cols - 1,
            });
            self.drag_mode = DragMode::Rows;
        }
    }

    fn drag_to_row(&mut self, row: usize, cols: usize) -> bool {
        if self.drag_mode != DragMode::Rows || cols == 0 || self.focus == Some((row, 0)) {
            return false;
        }
        let anchor_row = self.anchor.map_or(row, |(r, _)| r);
        self.focus = Some((row, 0));
        self.active_rect = Some(CellRect::from_corners((anchor_row, 0), (row, cols - 1)));
        true
    }

    fn select_column(&mut self, col: usize, rows: usize, shift: bool, ctrl: bool) {
        if rows == 0 {
            return;
        }
        if shift {
            let anchor_col = self.anchor.map_or(col, |(_, c)| c);
            if !ctrl {
                self.committed_rects.clear();
                self.excluded.clear();
            }
            self.anchor = Some((0, anchor_col));
            self.focus = Some((0, col));
            self.active_rect = Some(CellRect::from_corners((0, anchor_col), (rows - 1, col)));
        } else if ctrl {
            self.commit_active();
            self.anchor = Some((0, col));
            self.focus = Some((0, col));
            self.active_rect = Some(CellRect {
                start_row: 0,
                end_row: rows - 1,
                start_col: col,
                end_col: col,
            });
        } else {
            self.committed_rects.clear();
            self.excluded.clear();
            self.anchor = Some((0, col));
            self.focus = Some((0, col));
            self.active_rect = Some(CellRect {
                start_row: 0,
                end_row: rows - 1,
                start_col: col,
                end_col: col,
            });
        }
        self.drag_mode = DragMode::None;
    }

    fn select_all(&mut self, rows: usize, cols: usize) {
        self.committed_rects.clear();
        self.excluded.clear();
        self.drag_mode = DragMode::None;
        if rows == 0 || cols == 0 {
            self.anchor = None;
            self.focus = None;
            self.active_rect = None;
        } else {
            self.anchor = Some((0, 0));
            self.focus = self
                .focus
                .filter(|&(r, c)| r < rows && c < cols)
                .or(Some((0, 0)));
            self.active_rect = Some(CellRect {
                start_row: 0,
                end_row: rows - 1,
                start_col: 0,
                end_col: cols - 1,
            });
        }
    }

    fn extend_focus(&mut self, row: usize, col: usize) {
        let anchor = self.anchor.or(self.focus).unwrap_or((row, col));
        self.anchor = Some(anchor);
        self.focus = Some((row, col));
        self.active_rect = Some(CellRect::from_corners(anchor, (row, col)));
        self.drag_mode = DragMode::None;
    }

    fn end_drag(&mut self) {
        self.drag_mode = DragMode::None;
    }

    fn clear(&mut self) {
        *self = Self::default();
    }

    fn clamp(&mut self, rows: usize, cols: usize) {
        if rows == 0 || cols == 0 {
            self.clear();
            return;
        }
        self.active_rect = self.active_rect.and_then(|r| r.clamped(rows, cols));
        self.committed_rects = self
            .committed_rects
            .iter()
            .filter_map(|r| r.clamped(rows, cols))
            .collect();
        self.excluded.retain(|&(r, c)| r < rows && c < cols);
        self.anchor = self.anchor.map(|(r, c)| (r.min(rows - 1), c.min(cols - 1)));
        self.focus = self.focus.map(|(r, c)| (r.min(rows - 1), c.min(cols - 1)));
        if self.active_rect.is_none() && self.committed_rects.is_empty() {
            self.clear();
        }
    }

    fn clamped_rects(&self, rows: usize, cols: usize) -> Vec<CellRect> {
        self.committed_rects
            .iter()
            .copied()
            .chain(self.active_rect)
            .filter_map(|r| r.clamped(rows, cols))
            .collect()
    }

    fn selected_count(&self, rows: usize, cols: usize) -> usize {
        if rows == 0 || cols == 0 {
            return 0;
        }
        if self.committed_rects.is_empty() && self.excluded.is_empty() {
            return self
                .active_rect
                .and_then(|r| r.clamped(rows, cols))
                .map_or(0, CellRect::area);
        }
        if self.active_rect.is_none() && self.committed_rects.len() == 1 {
            let Some(rect) = self.committed_rects[0].clamped(rows, cols) else {
                return 0;
            };
            let removed = self
                .excluded
                .iter()
                .filter(|&&(r, c)| rect.contains(r, c))
                .count();
            return rect.area().saturating_sub(removed);
        }
        // The status bar asks on every render. Within a band between two row
        // edges the union of selected column intervals has constant width.
        let mut rects = self.clamped_rects(rows, cols);
        rects.sort_unstable_by_key(|r| r.start_col);
        let mut edges: Vec<_> = rects.iter().flat_map(|r| [r.start_row, r.end_row + 1]).collect();
        edges.sort_unstable();
        edges.dedup();
        let mut count = 0;
        for band in edges.windows(2) {
            let mut end = 0;
            for r in &rects {
                if r.start_row <= band[0] && band[0] <= r.end_row && r.end_col >= end {
                    count += (band[1] - band[0]) * (r.end_col + 1 - end.max(r.start_col));
                    end = r.end_col + 1;
                }
            }
        }
        count - self.excluded.iter().filter(|&&(row, col)| {
            !self.active_rect.is_some_and(|r| r.contains(row, col))
                && rects.iter().any(|r| r.contains(row, col))
        }).count()
    }

    fn has_selection(&self, rows: usize, cols: usize) -> bool {
        if rows == 0 || cols == 0 {
            return false;
        }
        if self.active_rect.and_then(|r| r.clamped(rows, cols)).is_some() {
            return true;
        }
        self.selected_count(rows, cols) > 0
    }

    fn row_has_selection(&self, row: usize, cols: usize) -> bool {
        if cols == 0 {
            return false;
        }
        if self
            .active_rect
            .is_some_and(|r| row >= r.start_row && row <= r.end_row && r.start_col < cols)
        {
            return true;
        }
        self.committed_rects.iter().any(|r| {
            if row < r.start_row || row > r.end_row || r.start_col >= cols {
                return false;
            }
            let end_col = r.end_col.min(cols - 1);
            if self.excluded.is_empty() {
                return true;
            }
            (r.start_col..=end_col).any(|c| !self.excluded.contains(&(row, c)))
        })
    }

    fn selected_columns(&self, rows: usize, cols: usize) -> Vec<usize> {
        let rects = self.clamped_rects(rows, cols);
        (0..cols).filter(|&c| {
            rects.iter().any(|r| r.start_col <= c && c <= r.end_col && (
                r.end_row - r.start_row >= self.excluded.len()
                    || (r.start_row..=r.end_row).any(|row| self.is_selected(row, c))
            ))
        }).collect()
    }

    fn indices_from_rects(&self, rects: &[CellRect]) -> (Vec<usize>, Vec<usize>) {
        let mut row_ranges: Vec<(usize, usize)> =
            rects.iter().map(|r| (r.start_row, r.end_row)).collect();
        row_ranges.sort_unstable();
        let mut rows = Vec::new();
        for (start, end) in row_ranges {
            let next_start = rows.last().map_or(start, |&last: &usize| start.max(last + 1));
            if next_start <= end {
                rows.extend(next_start..=end);
            }
        }

        let col_count = rects.iter().map(|r| r.end_col + 1).max().unwrap_or(0);
        let row_count = rows.last().map_or(0, |last| last + 1);
        if !self.excluded.is_empty() {
            rows.retain(|&r| self.row_has_selection(r, col_count));
        }
        (rows, self.selected_columns(row_count, col_count))
    }

    fn selected_indices(&self, rows: usize, cols: usize) -> (Vec<usize>, Vec<usize>) {
        let rects = self.clamped_rects(rows, cols);
        if rects.is_empty() {
            return (Vec::new(), Vec::new());
        }
        self.indices_from_rects(&rects)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyMode {
    Display,
    LeftOnly,
    RightOnly,
}

fn escape_tsv_field(value: &str) -> Cow<'_, str> {
    if value.contains(['\t', '\n', '\r', '"']) {
        let mut escaped = String::with_capacity(value.len() + 2);
        escaped.push('"');
        for ch in value.chars() {
            if ch == '"' {
                escaped.push('"');
            }
            escaped.push(ch);
        }
        escaped.push('"');
        Cow::Owned(escaped)
    } else {
        Cow::Borrowed(value)
    }
}

type FilterOpenHandler = Rc<dyn Fn(FilterKey, Point<Pixels>, &mut Window, &mut GpuiApp)>;
type CellMenuOpenHandler = Rc<dyn Fn(GridPane, Point<Pixels>, &mut Window, &mut GpuiApp)>;
type HideColumnHandler = Rc<dyn Fn(String, &mut Window, &mut GpuiApp)>;

// Row-major view positions, compressed to one entry per nonempty 64-cell block.
// The cumulative count supports both jumping and displaying the current ordinal.
#[derive(Default)]
struct CellHits {
    // Uniform full grids need neither bitmaps nor binary searches.
    uniform: Option<(bool, bool)>,
    blocks: Vec<HitBlock>,
    len: usize,
}

struct HitBlock {
    word: usize,
    before: usize,
    left: u64,
    right: u64,
}

impl CellHits {
    fn full(len: usize, sides: (bool, bool)) -> Self {
        Self { uniform: Some(sides), blocks: Vec::new(), len }
    }

    fn push(&mut self, pos: usize, (left, right): (bool, bool)) {
        if !left && !right {
            return;
        }
        debug_assert!(self.uniform.is_none());
        let word = pos / 64;
        if self.blocks.last().is_none_or(|b| b.word != word) {
            self.blocks.push(HitBlock { word, before: self.len, left: 0, right: 0 });
        }
        let block = self.blocks.last_mut().unwrap();
        let bit = 1u64 << (pos % 64);
        debug_assert_eq!((block.left | block.right) & bit, 0);
        if left { block.left |= bit; }
        if right { block.right |= bit; }
        self.len += 1;
    }

    // Number of hits strictly before this position, and which sides match here.
    fn lookup(&self, pos: usize) -> (usize, (bool, bool)) {
        if let Some(sides) = self.uniform {
            return if pos < self.len { (pos, sides) } else { (self.len, (false, false)) };
        }
        let word = pos / 64;
        let i = self.blocks.partition_point(|b| b.word < word);
        let Some(block) = self.blocks.get(i) else { return (self.len, (false, false)) };
        if block.word != word {
            return (block.before, (false, false));
        }
        let bit = 1u64 << (pos % 64);
        let before = ((block.left | block.right) & (bit - 1)).count_ones() as usize;
        (block.before + before, (block.left & bit != 0, block.right & bit != 0))
    }

    fn ordinal(&self, pos: Option<usize>) -> usize {
        let Some(pos) = pos else { return 0 };
        let (before, (left, right)) = self.lookup(pos);
        if left || right { before + 1 } else { 0 }
    }

    fn neighbor(&self, pos: Option<usize>, back: bool) -> Option<(usize, (bool, bool))> {
        if self.len == 0 {
            return None;
        }
        let rank = match pos {
            None => if back { self.len - 1 } else { 0 },
            Some(pos) => {
                let (before, (l, r)) = self.lookup(pos);
                if back {
                    before.checked_sub(1).unwrap_or(self.len - 1)
                } else {
                    (before + usize::from(l || r)) % self.len
                }
            }
        };
        if let Some(sides) = self.uniform {
            return Some((rank, sides));
        }
        let i = self.blocks.partition_point(|b| b.before <= rank) - 1;
        let block = &self.blocks[i];
        let mut bits = block.left | block.right;
        for _ in block.before..rank {
            bits &= bits - 1;
        }
        let offset = bits.trailing_zeros() as usize;
        let bit = 1u64 << offset;
        Some((block.word * 64 + offset, (block.left & bit != 0, block.right & bit != 0)))
    }
}

// View positions refer to aligned rows, not raw SAS observations. Keep a
// shared snapshot for search/export, but don't allocate an identity vector.
#[derive(Debug)]
enum ViewRows {
    All(usize),
    Filtered(Vec<usize>),
}

impl ViewRows {
    fn len(&self) -> usize {
        match self { Self::All(n) => *n, Self::Filtered(rows) => rows.len() }
    }

    fn is_empty(&self) -> bool { self.len() == 0 }

    fn get(&self, index: usize) -> Option<usize> {
        match self {
            Self::All(n) => (index < *n).then_some(index),
            Self::Filtered(rows) => rows.get(index).copied(),
        }
    }

    fn iter(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        (0..self.len()).map(|i| match self { Self::All(_) => i, Self::Filtered(rows) => rows[i] })
    }
}

struct SearchSnapshot {
    data: DiffData,
    rows: Arc<ViewRows>,
    cols: Vec<usize>,
}

impl SearchSnapshot {
    fn search(&self, query: &str, cancelled: impl Fn() -> bool) -> Option<CellHits> {
        let needle = query.trim().to_lowercase();
        let mut hits = CellHits::default();
        if needle.is_empty() || self.cols.is_empty() {
            return Some(hits);
        }
        for (vr, row) in self.rows.iter().enumerate() {
            for (vc, &col) in self.cols.iter().enumerate() {
                let pos = vr * self.cols.len() + vc;
                if pos % 1024 == 0 && cancelled() {
                    return None;
                }
                hits.push(pos, self.data.search_sides(row, col, &needle));
            }
        }
        Some(hits)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Navigation {
    Difference,
    Search,
}

// Share large filter sets with a refresh worker without retaining the old datasets.
type ColumnFilters = HashMap<FilterKey, Arc<HashSet<String>>>;

#[derive(Clone, Default)]
struct ViewOptions {
    keys: Vec<String>,
    hidden: HashSet<String>,
    filters: ColumnFilters,
    only_diffs: bool,
}

struct GridCore {
    data: DiffData,
    only_diffs: bool,
    differences: CellHits,
    matches: CellHits,
    visible_rows: Arc<ViewRows>,
    visible_cols: Vec<usize>,
    /// Lowercased values. An absent key accepts all rows; an empty set accepts none.
    filters: ColumnFilters,
    open_filter_key: Option<FilterKey>,
    selection: CellSelection,
}

impl GridCore {
    fn new(data: DiffData, filters: ColumnFilters, only_diffs: bool) -> Self {
        let visible_cols = (0..data.columns.len())
            .filter(|&i| !data.is_column_hidden(i))
            .collect();
        let mut core = Self {
            data,
            only_diffs,
            differences: CellHits::default(),
            matches: CellHits::default(),
            visible_rows: Arc::new(ViewRows::All(0)),
            visible_cols,
            filters,
            open_filter_key: None,
            selection: CellSelection::default(),
        };
        core.retain_visible_filters();
        core.rebuild_view();
        core
    }

    fn view_options(&self) -> ViewOptions {
        ViewOptions {
            keys: self.data.keys.clone(),
            hidden: self.data.hidden_columns.clone(),
            filters: self.filters.clone(),
            only_diffs: self.only_diffs,
        }
    }

    fn search_snapshot(&self) -> SearchSnapshot {
        SearchSnapshot {
            data: self.data.clone(),
            rows: self.visible_rows.clone(),
            cols: self.visible_cols.clone(),
        }
    }

    fn focus_position(&self) -> Option<usize> {
        let (row, col) = self.selection.focus?;
        self.selection.is_selected(row, col).then_some(row * self.visible_cols.len() + col)
    }

    fn navigate(&mut self, target: Navigation, back: bool, pane: GridPane) -> Option<GridPane> {
        let hits = match target {
            Navigation::Difference => &self.differences,
            Navigation::Search => &self.matches,
        };
        let (pos, sides) = hits.neighbor(self.focus_position(), back)?;
        let cols = self.visible_cols.len();
        self.selection.select_single(pos / cols, pos % cols);
        Some(pane.for_hit(sides))
    }

    fn split_pane_for_focus(&self) -> GridPane {
        let Some(pos) = self.focus_position() else { return GridPane::SplitLeft };
        let (_, sides) = self.matches.lookup(pos);
        let sides = if sides == (false, false) { self.differences.lookup(pos).1 } else { sides };
        GridPane::SplitLeft.for_hit(sides)
    }

    fn toggle_only_diffs(&mut self) {
        self.only_diffs = !self.only_diffs;
        self.selection.clear();
        // When every source row differs, neither filters nor view positions change.
        if !self.all_rows_differ() {
            self.rebuild_view();
        }
    }

    fn source_col(&self, view_col: usize) -> Option<usize> {
        self.visible_cols.get(view_col).copied()
    }

    fn rebuild_visible_cols(&mut self) {
        self.visible_cols = (0..self.data.columns.len())
            .filter(|&i| !self.data.is_column_hidden(i))
            .collect();
    }

    fn set_column_hidden(&mut self, upper: &str, hidden: bool) -> bool {
        if !self.data.set_column_hidden(upper, hidden) {
            return false;
        }
        if hidden {
            self.filters.remove(&FilterKey::Column(upper.to_owned()));
        }
        self.selection.clear();
        self.rebuild_visible_cols();
        self.rebuild_view();
        true
    }

    fn set_columns_hidden_batch(&mut self, uppers: &[String], hidden: bool) -> bool {
        let mut changed = false;
        for upper in uppers {
            if !self.data.col_index_by_upper.contains_key(upper) {
                continue;
            }
            let updated = if hidden {
                self.data.hidden_columns.insert(upper.clone())
            } else {
                self.data.hidden_columns.remove(upper)
            };
            if updated {
                changed = true;
                if hidden {
                    self.filters.remove(&FilterKey::Column(upper.clone()));
                }
            }
        }
        if changed {
            self.data.recompute_diffs();
            self.selection.clear();
            self.rebuild_visible_cols();
            self.rebuild_view();
        }
        changed
    }

    fn hide_selected_columns(&mut self) -> usize {
        let sel_cols = self.selection.selected_columns(self.visible_rows.len(), self.visible_cols.len());
        let uppers: Vec<String> = sel_cols
            .into_iter()
            .filter_map(|vc| {
                let sc = self.source_col(vc)?;
                Some(self.data.columns[sc].name.to_ascii_uppercase())
            })
            .collect();
        let mut hidden_count = 0;
        for upper in uppers {
            if self.data.hidden_columns.insert(upper.clone()) {
                self.filters.remove(&FilterKey::Column(upper));
                hidden_count += 1;
            }
        }
        if hidden_count > 0 {
            self.data.recompute_diffs();
            self.selection.clear();
            self.rebuild_visible_cols();
            self.rebuild_view();
        }
        hidden_count
    }

    fn show_all_columns(&mut self) -> bool {
        if !self.data.show_all_columns() {
            return false;
        }
        self.selection.clear();
        self.rebuild_visible_cols();
        self.rebuild_view();
        true
    }

    fn selected_column_count(&self) -> usize {
        self.selection
            .selected_columns(self.visible_rows.len(), self.visible_cols.len())
            .len()
    }

    fn cell_copy_value(&self, source_row: usize, data_col: usize, mode: CopyMode) -> String {
        let diff = self.data.cell_diff(source_row, data_col);
        let (left, right) = self.data.formatted_pair(source_row, data_col);
        match mode {
            CopyMode::Display => match diff {
                CellDiff::Same | CellDiff::LeftOnly => left.unwrap_or_default(),
                CellDiff::RightOnly => right.unwrap_or_default(),
                CellDiff::Changed => format!(
                    "{} → {}",
                    left.unwrap_or_else(|| "[不存在]".into()),
                    right.unwrap_or_else(|| "[不存在]".into()),
                ),
            },
            CopyMode::LeftOnly => left.unwrap_or_default(),
            CopyMode::RightOnly => right.unwrap_or_default(),
        }
    }

    fn copy_selected_text(&self, mode: CopyMode, include_headers: bool) -> Option<(String, usize)> {
        let (sel_rows, sel_cols) =
            self.selection.selected_indices(self.visible_rows.len(), self.visible_cols.len());
        if sel_rows.is_empty() || sel_cols.is_empty() {
            return None;
        }
        if !include_headers && sel_rows.len() == 1 && sel_cols.len() == 1 {
            let source_row = self.source_row(sel_rows[0])?;
            let source_col = self.source_col(sel_cols[0])?;
            return Some((self.cell_copy_value(source_row, source_col, mode), 1));
        }

        let mut out = String::new();
        if include_headers {
            for (i, &view_col) in sel_cols.iter().enumerate() {
                if i > 0 {
                    out.push('\t');
                }
                if let Some(source_col) = self.source_col(view_col) {
                    out.push_str(&escape_tsv_field(&self.data.columns[source_col].name));
                }
            }
            out.push('\n');
        }

        let mut copied_cells = 0;
        for (row_pos, &view_row) in sel_rows.iter().enumerate() {
            if row_pos > 0 {
                out.push('\n');
            }
            let Some(source_row) = self.source_row(view_row) else {
                continue;
            };
            for (col_pos, &view_col) in sel_cols.iter().enumerate() {
                if col_pos > 0 {
                    out.push('\t');
                }
                if self.selection.is_selected(view_row, view_col)
                    && let Some(source_col) = self.source_col(view_col)
                {
                    let value = self.cell_copy_value(source_row, source_col, mode);
                    out.push_str(&escape_tsv_field(&value));
                    copied_cells += 1;
                }
            }
        }
        (copied_cells > 0).then_some((out, copied_cells))
    }

    fn selection_has_sides(&self) -> (bool, bool) {
        let (sel_rows, sel_cols) =
            self.selection.selected_indices(self.visible_rows.len(), self.visible_cols.len());
        let mut has_left = false;
        let mut has_right = false;
        for &view_row in &sel_rows {
            let Some(source_row) = self.source_row(view_row) else {
                continue;
            };
            for &view_col in &sel_cols {
                if !self.selection.is_selected(view_row, view_col) {
                    continue;
                }
                let Some(source_col) = self.source_col(view_col) else {
                    continue;
                };
                let (left, right) = self.data.cells(source_row, source_col);
                has_left |= left.is_some();
                has_right |= right.is_some();
                if has_left && has_right {
                    return (true, true);
                }
            }
        }
        (has_left, has_right)
    }

    #[cfg(test)]
    fn cell_text(&self, row: usize, column: usize) -> (String, bool) {
        let diff = self.data.cell_diff(row, column);
        let (left, right) = self.data.formatted_pair(row, column);
        if diff == CellDiff::Same {
            (left.unwrap_or_default(), false)
        } else {
            (
                format!(
                    "{} → {}",
                    left.unwrap_or_else(|| "[不存在]".into()),
                    right.unwrap_or_else(|| "[不存在]".into()),
                ),
                true,
            )
        }
    }

    fn source_row(&self, view_row: usize) -> Option<usize> {
        self.visible_rows.get(view_row)
    }

    fn all_rows_differ(&self) -> bool {
        let data = &self.data;
        let same = data.rows() - data.changed_rows - data.left_only_rows - data.right_only_rows;
        (same == 0 || self.row_has_difference(RowDiff::Same))
            && (data.left_only_rows == 0 || self.row_has_difference(RowDiff::LeftOnly))
            && (data.right_only_rows == 0 || self.row_has_difference(RowDiff::RightOnly))
    }

    fn row_has_difference(&self, diff: RowDiff) -> bool {
        // A one-sided column can differ even when all shared values agree.
        match diff {
            RowDiff::Same => self.data.left_only_cols + self.data.right_only_cols > 0,
            RowDiff::LeftOnly => self.visible_cols.len() > self.data.right_only_cols,
            RowDiff::RightOnly => self.visible_cols.len() > self.data.left_only_cols,
            RowDiff::Changed => true,
        }
    }

    fn row_passes(&self, source_row: usize, skip: Option<&FilterKey>) -> bool {
        if self.only_diffs && !self.row_has_difference(self.data.row_diff(source_row)) {
            return false;
        }
        for (key, values) in &self.filters {
            if skip == Some(key) {
                continue;
            }
            if values.is_empty() {
                return false;
            }
            let Some(value) = self.data.filter_value_for_key(source_row, key) else {
                continue;
            };
            if !values.contains(&value.to_lowercase()) {
                return false;
            }
        }
        true
    }

    fn rebuild_view(&mut self) {
        self.matches = CellHits::default();
        self.visible_rows = Arc::new(if self.filters.is_empty() && (!self.only_diffs || self.all_rows_differ()) {
            ViewRows::All(self.data.rows())
        } else if (self.only_diffs && self.data.diff_count == 0) || self.filters.values().any(|set| set.is_empty()) {
            ViewRows::All(0)
        } else {
            ViewRows::Filtered((0..self.data.rows()).filter(|&row| self.row_passes(row, None)).collect())
        });
        self.selection.clamp(self.visible_rows.len(), self.visible_cols.len());
        self.differences = self.index_differences();
    }

    fn index_differences(&self) -> CellHits {
        let mut hits = CellHits::default();
        if self.data.diff_count == 0 || self.visible_rows.is_empty() {
            return hits;
        }
        let len = self.visible_rows.len() * self.visible_cols.len();
        if self.data.changed_cells == self.data.rows() * self.visible_cols.len() {
            return CellHits::full(len, (true, true));
        }
        if (self.data.right.rows == 0 && self.data.right_only_cols == 0)
            || (self.data.left.rows == 0 && self.data.left_only_cols == 0)
        {
            return CellHits::full(len, (self.data.right.rows == 0, self.data.left.rows == 0));
        }
        let cols: Vec<_> = self.visible_cols.iter().copied().enumerate().collect();
        let changed: Vec<_> = cols.iter().copied()
            .filter(|&(_, sc)| self.data.columns[sc].diff != ColumnDiff::Same).collect();
        let one_sided: Vec<_> = changed.iter().copied()
            .filter(|&(_, sc)| self.data.columns[sc].diff != ColumnDiff::Changed).collect();
        for (vr, sr) in self.visible_rows.iter().enumerate() {
            let candidates = match self.data.row_diff(sr) {
                RowDiff::Same => &one_sided,
                RowDiff::Changed => &changed,
                RowDiff::LeftOnly | RowDiff::RightOnly => &cols,
            };
            for &(vc, sc) in candidates {
                let sides = match self.data.cell_diff(sr, sc) {
                    CellDiff::Same => continue,
                    CellDiff::LeftOnly => (true, false),
                    CellDiff::RightOnly => (false, true),
                    CellDiff::Changed => (true, true),
                };
                hits.push(vr * cols.len() + vc, sides);
            }
        }
        hits
    }

    fn filter_options(&self, key: &FilterKey) -> Vec<FilterOption> {
        let mut by_key: HashMap<String, usize> = HashMap::new();
        let mut options: Vec<FilterOption> = Vec::new();
        for row in 0..self.data.rows() {
            if !self.row_passes(row, Some(key)) {
                continue;
            }
            let Some(value) = self.data.filter_value_for_key(row, key) else {
                continue;
            };
            let norm = value.to_lowercase();
            if let Some(&idx) = by_key.get(&norm) {
                options[idx].count += 1;
            } else {
                by_key.insert(norm.clone(), options.len());
                options.push(FilterOption {
                    value,
                    key: norm,
                    count: 1,
                });
            }
        }
        match key {
            FilterKey::RowStatus => {
                options.sort_by_key(|opt| match opt.value.as_str() {
                    "~ 变更行" => 0u8,
                    "- 仅左行" => 1u8,
                    "+ 仅右行" => 2u8,
                    _ => 3u8,
                });
            }
            FilterKey::Column(_) => {
                options.sort_by(|a, b| a.key.cmp(&b.key));
            }
        }
        options
    }

    fn is_filtered(&self, key: &FilterKey) -> bool {
        self.filters.contains_key(key)
    }

    fn active_filter_count(&self) -> usize {
        self.filters.len()
    }

    fn apply_filter(
        &mut self,
        key: FilterKey,
        selected: HashSet<String>,
        total_options: usize,
        had_search: bool,
    ) {
        if !had_search && total_options > 0 && selected.len() == total_options {
            self.filters.remove(&key);
        } else {
            self.filters.insert(key, Arc::new(selected));
        }
        self.selection.clear();
        self.rebuild_view();
    }

    fn clear_filter(&mut self, key: &FilterKey) {
        self.filters.remove(key);
        self.selection.clear();
        self.rebuild_view();
    }

    fn clear_all_filters(&mut self) {
        self.filters.clear();
        self.selection.clear();
        self.rebuild_view();
    }

    fn set_tolerance(&mut self, tolerance: f64) {
        self.data.set_tolerance(tolerance);
        self.selection.clear();
        self.rebuild_view();
    }

    fn install_refresh(&mut self, prepared: Self, original: &ViewOptions) {
        // Edits made while the worker was reading the files take precedence.
        if self.only_diffs == original.only_diffs && self.filters == original.filters
            && self.data.hidden_columns == original.hidden && self.data.keys == original.keys
        {
            *self = prepared;
        } else {
            if self.data.keys == original.keys {
                self.data.keys = prepared.data.keys.clone();
            }
            self.replace_data(prepared.data);
        }
    }

    fn replace_data(&mut self, mut data: DiffData) {
        let prev_hidden = std::mem::take(&mut self.data.hidden_columns);
        data.configure(prev_hidden, std::mem::take(&mut self.data.keys));
        self.data = data;
        self.selection.clear();
        self.retain_visible_filters();
        self.rebuild_visible_cols();
        self.rebuild_view();
    }

    fn retain_visible_filters(&mut self) {
        self.filters.retain(|key, _| match key {
            FilterKey::RowStatus => true,
            FilterKey::Column(upper) => {
                self.data.col_index_by_upper.contains_key(upper)
                    && !self.data.is_upper_hidden(upper)
            }
        });
    }
}

struct Grid {
    core: Rc<RefCell<GridCore>>,
    pane: GridPane,
    synced_table_events: usize,
    table_focus_cell: Option<(usize, usize)>,
    on_open_filter: FilterOpenHandler,
    on_open_cell_menu: CellMenuOpenHandler,
    on_hide_column: HideColumnHandler,
}

impl Grid {
    fn new(
        core: Rc<RefCell<GridCore>>,
        pane: GridPane,
        on_open_filter: FilterOpenHandler,
        on_open_cell_menu: CellMenuOpenHandler,
        on_hide_column: HideColumnHandler,
    ) -> Self {
        Self {
            core,
            pane,
            synced_table_events: 0,
            table_focus_cell: None,
            on_open_filter,
            on_open_cell_menu,
            on_hide_column,
        }
    }

    fn on_table_select_cell(&mut self, view_row: usize, data_col: usize) -> bool {
        self.table_focus_cell = Some((view_row, data_col));
        if self.synced_table_events > 0 {
            self.synced_table_events -= 1;
            true
        } else {
            self.core.borrow_mut().selection.select_single(view_row, data_col);
            false
        }
    }

    fn on_table_clear_selection(&mut self) -> bool {
        self.table_focus_cell = None;
        if self.synced_table_events > 0 {
            self.synced_table_events -= 1;
            true
        } else {
            self.core.borrow_mut().selection.clear();
            false
        }
    }
}

fn filter_trigger_button(
    col_ix: usize,
    key: FilterKey,
    filtered: bool,
    open: bool,
    colors: &gpuicn::UiColors,
    on_open: FilterOpenHandler,
) -> impl IntoElement {
    let icon_color = if filtered || open {
        colors.info
    } else {
        colors.muted_foreground.opacity(0.75)
    };
    let hover_bg = if filtered {
        colors.info.opacity(0.24)
    } else {
        colors.accent
    };
    let mut btn = div()
        .id(("col-filter-btn", col_ix))
        .flex_shrink_0()
        .w(px(20.))
        .h(px(20.))
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(4.))
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg))
        .on_mouse_down(MouseButton::Left, |_, _, cx| {
            cx.stop_propagation();
        })
        .on_click(move |event, window, cx| {
            cx.stop_propagation();
            on_open(key.clone(), event.position(), window, cx);
        })
        .child(svg().path("icons/lucide/funnel.svg").size(px(12.)).text_color(icon_color));
    if filtered {
        btn = btn.bg(colors.info.opacity(0.16));
    } else if open {
        btn = btn.bg(colors.accent);
    }
    btn
}

fn hide_column_button(
    col_ix: usize,
    upper: String,
    colors: &gpuicn::UiColors,
    on_hide: HideColumnHandler,
) -> impl IntoElement {
    let icon_color = colors.muted_foreground.opacity(0.72);
    let hover_bg = colors.accent;
    div()
        .id(("col-hide-btn", col_ix))
        .flex_shrink_0()
        .w(px(20.))
        .h(px(20.))
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(4.))
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg))
        .on_mouse_down(MouseButton::Left, |_, _, cx| {
            cx.stop_propagation();
        })
        .on_click(move |_, window, cx| {
            cx.stop_propagation();
            on_hide(upper.clone(), window, cx);
        })
        .child(svg().path("icons/lucide/eye-off.svg").size(px(12.)).text_color(icon_color))
}

fn sync_table_focus_from_selection(
    table: &mut TableState<Grid>,
    cx: &mut Context<TableState<Grid>>,
) {
    let focus_selected = {
        let core = table.delegate().core.borrow();
        let rows = core.visible_rows.len();
        let cols = core.visible_cols.len();
        core.selection
            .focus
            .filter(|&(vr, dc)| vr < rows && dc < cols && core.selection.is_selected(vr, dc))
    };
    table.delegate_mut().table_focus_cell = focus_selected;
    table.delegate_mut().synced_table_events += 1;
    if let Some((vr, dc)) = focus_selected {
        table.set_selected_cell(vr, dc + 1, cx);
    } else {
        table.clear_selection(cx);
    }
}

fn clear_table_focus_only(table: &mut TableState<Grid>, cx: &mut Context<TableState<Grid>>) {
    if table.selected_cell().is_some() || table.delegate().table_focus_cell.is_some() {
        table.delegate_mut().table_focus_cell = None;
        table.delegate_mut().synced_table_events += 1;
        table.clear_selection(cx);
    } else {
        cx.notify();
    }
}

impl TableDelegate for Grid {
    fn columns_count(&self, _: &GpuiApp) -> usize {
        self.core.borrow().visible_cols.len() + 1
    }

    fn rows_count(&self, _: &GpuiApp) -> usize {
        self.core.borrow().visible_rows.len()
    }

    fn column(&self, col: usize, _: &GpuiApp) -> Column {
        if col == 0 {
            let width = match self.pane {
                GridPane::Unified => px(108.),
                GridPane::SplitLeft | GridPane::SplitRight => px(74.),
            };
            return Column::new("row-number", "行号")
                .width(width)
                .p_0()
                .fixed_left()
                .selectable(false);
        }
        let core = self.core.borrow();
        let source_col = core.visible_cols[col - 1];
        let column = &core.data.columns[source_col];
        let label = match (column.left, column.right) {
            (None, Some(_)) => format!("{}（仅右）", column.name),
            (Some(_), None) => format!("{}（仅左）", column.name),
            _ => column.name.clone(),
        };
        let width = match self.pane {
            GridPane::Unified => px(220.),
            GridPane::SplitLeft | GridPane::SplitRight => px(180.),
        };
        Column::new(format!("sas-column-{source_col}"), label)
            .width(width)
            .resizable(true)
            .p_0()
    }

    fn th_bg(&self, col: usize, cx: &GpuiApp) -> Option<Background> {
        if col == 0 {
            return None;
        }
        let theme = UiTheme::read(cx);
        let palette = DiffPalette::from_theme(theme);
        let core = self.core.borrow();
        let source_col = core.visible_cols[col - 1];
        match (self.pane, core.data.columns[source_col].diff) {
            (GridPane::Unified, ColumnDiff::LeftOnly)
            | (GridPane::SplitLeft, ColumnDiff::LeftOnly) => Some(palette.removed_bg.into()),
            (GridPane::Unified, ColumnDiff::RightOnly)
            | (GridPane::SplitRight, ColumnDiff::RightOnly) => Some(palette.added_bg.into()),
            (GridPane::SplitLeft, ColumnDiff::RightOnly)
            | (GridPane::SplitRight, ColumnDiff::LeftOnly) => {
                Some(theme.colors.muted.opacity(0.55).into())
            }
            (_, ColumnDiff::Changed) => Some(palette.changed_bg.into()),
            (_, ColumnDiff::Same) => None,
        }
    }

    fn render_th(
        &mut self,
        col: usize,
        _: &mut Window,
        cx: &mut Context<TableState<Self>>,
    ) -> impl IntoElement {
        let theme = UiTheme::read(cx);
        let colors = &theme.colors;
        let palette = DiffPalette::from_theme(theme);
        let on_open = self.on_open_filter.clone();
        let pane = self.pane;

        if col == 0 {
            let key = FilterKey::RowStatus;
            let (filtered, open) = {
                let core = self.core.borrow();
                (core.is_filtered(&key), core.open_filter_key.as_ref() == Some(&key))
            };
            return div()
                .size_full()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(4.))
                .pl(px(8.))
                .pr(px(4.))
                .child(
                    div()
                        .id("select-all-corner")
                        .flex_1()
                        .h_full()
                        .flex()
                        .items_center()
                        .truncate()
                        .cursor_pointer()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|table, _, window, cx| {
                                cx.stop_propagation();
                                window.focus(&table.focus_handle(cx), cx);
                                {
                                    let mut core = table.delegate().core.borrow_mut();
                                    let rows = core.visible_rows.len();
                                    let cols = core.visible_cols.len();
                                    core.selection.select_all(rows, cols);
                                }
                                sync_table_focus_from_selection(table, cx);
                            }),
                        )
                        .child("行号"),
                )
                .child(filter_trigger_button(col, key, filtered, open, colors, on_open))
                .into_any_element();
        }

        let (source_col, col_name, col_diff, changed_cells, upper, key, filtered, open) = {
            let core = self.core.borrow();
            let source_col = core.visible_cols[col - 1];
            let column = &core.data.columns[source_col];
            let upper = column.name.to_ascii_uppercase();
            let key = FilterKey::Column(upper.clone());
            let filtered = core.is_filtered(&key);
            let open = core.open_filter_key.as_ref() == Some(&key);
            (
                source_col,
                column.name.clone(),
                column.diff,
                column.changed_cells,
                upper,
                key,
                filtered,
                open,
            )
        };
        let hide_btn = hide_column_button(source_col, upper, colors, self.on_hide_column.clone());
        let filter_btn = filter_trigger_button(col, key, filtered, open, colors, on_open);
        let row = div()
            .size_full()
            .flex()
            .items_center()
            .gap(px(4.))
            .pl(px(8.))
            .pr(px(4.))
            .min_w_0();
        match (pane, col_diff) {
            (GridPane::SplitLeft, ColumnDiff::RightOnly) => row
                .child(div().flex_1().min_w_0().truncate().text_color(colors.muted_foreground).child(col_name))
                .child(diff_pill("仅右", colors.muted, colors.muted_foreground))
                .child(hide_btn)
                .child(filter_btn)
                .into_any_element(),
            (GridPane::SplitRight, ColumnDiff::LeftOnly) => row
                .child(div().flex_1().min_w_0().truncate().text_color(colors.muted_foreground).child(col_name))
                .child(diff_pill("仅左", colors.muted, colors.muted_foreground))
                .child(hide_btn)
                .child(filter_btn)
                .into_any_element(),
            (_, ColumnDiff::LeftOnly) => row
                .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).text_color(palette.removed_bar).child("-"))
                .child(div().flex_1().min_w_0().truncate().font_weight(FontWeight::SEMIBOLD).text_color(palette.removed_fg).child(col_name))
                .child(diff_pill("仅左", palette.removed_emphasis_bg, palette.removed_fg))
                .child(hide_btn)
                .child(filter_btn)
                .into_any_element(),
            (_, ColumnDiff::RightOnly) => row
                .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).text_color(palette.added_bar).child("+"))
                .child(div().flex_1().min_w_0().truncate().font_weight(FontWeight::SEMIBOLD).text_color(palette.added_fg).child(col_name))
                .child(diff_pill("仅右", palette.added_emphasis_bg, palette.added_fg))
                .child(hide_btn)
                .child(filter_btn)
                .into_any_element(),
            (_, ColumnDiff::Changed) => row
                .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).text_color(palette.changed_bar).child("~"))
                .child(div().flex_1().min_w_0().truncate().font_weight(FontWeight::SEMIBOLD).text_color(palette.changed_fg).child(col_name))
                .child(diff_pill(changed_cells.to_string(), palette.changed_row_bg, palette.changed_fg))
                .child(hide_btn)
                .child(filter_btn)
                .into_any_element(),
            (_, ColumnDiff::Same) => row
                .child(div().flex_1().min_w_0().truncate().child(col_name))
                .child(hide_btn)
                .child(filter_btn)
                .into_any_element(),
        }
    }

    fn render_tr(
        &mut self,
        view_row: usize,
        _: &mut Window,
        cx: &mut Context<TableState<Self>>,
    ) -> Stateful<Div> {
        let theme = UiTheme::read(cx);
        let palette = DiffPalette::from_theme(theme);
        let muted_bg = theme.colors.muted.opacity(0.35);
        let tr = div().id(("row", view_row));
        let row_diff = {
            let core = self.core.borrow();
            let Some(row) = core.source_row(view_row) else {
                return tr;
            };
            core.data.row_diff(row)
        };
        match (self.pane, row_diff) {
            (GridPane::SplitLeft, RowDiff::RightOnly)
            | (GridPane::SplitRight, RowDiff::LeftOnly) => tr.bg(muted_bg),
            (_, RowDiff::LeftOnly) => tr.bg(palette.removed_row_bg),
            (_, RowDiff::RightOnly) => tr.bg(palette.added_row_bg),
            (_, RowDiff::Changed) => tr.bg(palette.changed_row_bg),
            (_, RowDiff::Same) => tr,
        }
    }

    fn render_td(
        &mut self,
        view_row: usize,
        col: usize,
        _: &mut Window,
        cx: &mut Context<TableState<Self>>,
    ) -> impl IntoElement {
        let theme = UiTheme::read(cx);
        let colors = &theme.colors;
        let palette = DiffPalette::from_theme(theme);
        let is_dark = theme.mode == ThemeMode::Dark;
        let pane = self.pane;

        if col == 0 {
            let (row_diff, side_label, row_selected) = {
                let core = self.core.borrow();
                let Some(row) = core.source_row(view_row) else {
                    return div().into_any_element();
                };
                let data_cols = core.visible_cols.len();
                (
                    core.data.row_diff(row),
                    core.data.row_side_gutter_label(row, pane),
                    core.selection.row_has_selection(view_row, data_cols),
                )
            };
            let base = match (pane, row_diff, side_label) {
                (GridPane::SplitLeft, _, None) | (GridPane::SplitRight, _, None) => div()
                    .size_full()
                    .flex()
                    .items_center()
                    .pl(px(11.))
                    .pr(px(8.))
                    .bg(colors.muted.opacity(0.45))
                    .text_color(colors.muted_foreground.opacity(0.6))
                    .child("·"),
                (_, RowDiff::LeftOnly, Some(line_no)) => div()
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
                    .child(line_no),
                (_, RowDiff::RightOnly, Some(line_no)) => div()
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
                    .child(line_no),
                (_, RowDiff::Changed, Some(line_no)) => div()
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
                    .child(line_no),
                (_, RowDiff::Same, Some(line_no)) => div()
                    .size_full()
                    .flex()
                    .items_center()
                    .pl(px(11.))
                    .pr(px(8.))
                    .text_color(colors.muted_foreground)
                    .child(line_no),
                (_, _, None) => div().size_full(),
            };
            return base
                .relative()
                .cursor_pointer()
                .when(row_selected, |el| {
                    el.child(
                        div()
                            .absolute()
                            .inset_0()
                            .bg(colors.info.opacity(if is_dark { 0.20 } else { 0.14 })),
                    )
                })
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |table, event: &MouseDownEvent, window, cx| {
                        cx.stop_propagation();
                        window.focus(&table.focus_handle(cx), cx);
                        {
                            let mut core = table.delegate().core.borrow_mut();
                            let cols = core.visible_cols.len();
                            core.selection.click_row(
                                view_row,
                                cols,
                                event.modifiers.shift,
                                event.modifiers.control || event.modifiers.platform,
                            );
                        }
                        sync_table_focus_from_selection(table, cx);
                    }),
                )
                .on_mouse_move(cx.listener(move |table, event: &MouseMoveEvent, _, cx| {
                    let is_row_drag = table.delegate().core.borrow().selection.drag_mode == DragMode::Rows;
                    if is_row_drag {
                        if event.dragging() {
                            let moved = {
                                let mut core = table.delegate().core.borrow_mut();
                                let cols = core.visible_cols.len();
                                core.selection.drag_to_row(view_row, cols)
                            };
                            if moved {
                                sync_table_focus_from_selection(table, cx);
                            }
                        } else {
                            table.delegate().core.borrow_mut().selection.end_drag();
                        }
                    }
                }))
                .into_any_element();
        }

        let data_col = col - 1;
        let (is_selected, edges, left, right, cell_diff, search_hit) = {
            let core = self.core.borrow();
            let Some(row) = core.source_row(view_row) else {
                return div().into_any_element();
            };
            let Some(source_col) = core.source_col(data_col) else {
                return div().into_any_element();
            };
            let data_cols = core.visible_cols.len();
            let is_selected = core.selection.is_selected(view_row, data_col);
            let edges = if is_selected {
                (
                    view_row == 0 || !core.selection.is_selected(view_row - 1, data_col),
                    view_row + 1 >= core.visible_rows.len()
                        || !core.selection.is_selected(view_row + 1, data_col),
                    data_col == 0 || !core.selection.is_selected(view_row, data_col - 1),
                    data_col + 1 >= data_cols
                        || !core.selection.is_selected(view_row, data_col + 1),
                )
            } else {
                (false, false, false, false)
            };
            let cell_diff = core.data.cell_diff(row, source_col);
            let (left, right) = core.data.formatted_for(row, source_col, cell_diff, Some(pane));
            let (_, (l, r)) = core.matches.lookup(view_row * data_cols + data_col);
            let search_hit = match pane {
                GridPane::Unified => l || r,
                GridPane::SplitLeft => l,
                GridPane::SplitRight => r,
            };
            (is_selected, edges, left, right, cell_diff, search_hit)
        };
        let (top_edge, bottom_edge, left_edge, right_edge) = edges;
        let is_focus = self.table_focus_cell == Some((view_row, data_col)) && is_selected;

        let cell_div = match (pane, cell_diff) {
            (GridPane::Unified, CellDiff::Same) => div()
                .size_full()
                .flex()
                .items_center()
                .px(px(8.))
                .overflow_hidden()
                .child(div().w_full().truncate().child(left.unwrap_or_default())),
            (GridPane::Unified, CellDiff::LeftOnly) => div()
                .size_full()
                .flex()
                .items_center()
                .gap(px(4.))
                .px(px(8.))
                .overflow_hidden()
                .bg(palette.removed_bg)
                .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).text_color(palette.removed_bar).child("-"))
                .child(div().flex_1().min_w_0().truncate().text_color(palette.removed_fg).child(left.unwrap_or_default())),
            (GridPane::Unified, CellDiff::RightOnly) => div()
                .size_full()
                .flex()
                .items_center()
                .gap(px(4.))
                .px(px(8.))
                .overflow_hidden()
                .bg(palette.added_bg)
                .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).text_color(palette.added_bar).child("+"))
                .child(div().flex_1().min_w_0().truncate().text_color(palette.added_fg).child(right.unwrap_or_default())),
            (GridPane::Unified, CellDiff::Changed) => div()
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
                        .child(format!("- {}", left.unwrap_or_default())),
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
                        .child(format!("+ {}", right.unwrap_or_default())),
                ),
            (GridPane::SplitLeft, CellDiff::Same) => div()
                .size_full()
                .flex()
                .items_center()
                .px(px(8.))
                .overflow_hidden()
                .child(div().w_full().truncate().child(left.unwrap_or_default())),
            (GridPane::SplitLeft, CellDiff::LeftOnly | CellDiff::Changed) => div()
                .size_full()
                .flex()
                .items_center()
                .gap(px(4.))
                .px(px(8.))
                .overflow_hidden()
                .bg(palette.removed_bg)
                .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).text_color(palette.removed_bar).child("-"))
                .child(div().flex_1().min_w_0().truncate().text_color(palette.removed_fg).child(left.unwrap_or_default())),
            (GridPane::SplitLeft, CellDiff::RightOnly) => div()
                .size_full()
                .bg(colors.muted.opacity(0.30)),
            (GridPane::SplitRight, CellDiff::Same) => div()
                .size_full()
                .flex()
                .items_center()
                .px(px(8.))
                .overflow_hidden()
                .child(div().w_full().truncate().child(right.unwrap_or_default())),
            (GridPane::SplitRight, CellDiff::RightOnly | CellDiff::Changed) => div()
                .size_full()
                .flex()
                .items_center()
                .gap(px(4.))
                .px(px(8.))
                .overflow_hidden()
                .bg(palette.added_bg)
                .child(div().flex_shrink_0().font_weight(FontWeight::BOLD).text_color(palette.added_bar).child("+"))
                .child(div().flex_1().min_w_0().truncate().text_color(palette.added_fg).child(right.unwrap_or_default())),
            (GridPane::SplitRight, CellDiff::LeftOnly) => div()
                .size_full()
                .bg(colors.muted.opacity(0.30)),
        };

        cell_div
            .relative()
            .when(search_hit, |el| {
                el.child(div().absolute().inset_0()
                    .bg(rgb(0xfbbf24).opacity(if is_dark { 0.22 } else { 0.18 }))
                    .border_b(px(3.)).border_color(rgb(0xd99a12)))
            })
            .when(is_selected, |el| {
                let mut overlay = div().absolute().inset_0().border_color(colors.info);
                if !is_focus {
                    overlay = overlay.bg(colors.info.opacity(if is_dark { 0.24 } else { 0.16 }));
                }
                el.child(
                    overlay
                        .when(top_edge, |d| d.border_t(px(2.)))
                        .when(bottom_edge, |d| d.border_b(px(2.)))
                        .when(left_edge, |d| d.border_l(px(2.)))
                        .when(right_edge, |d| d.border_r(px(2.))),
                )
            })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |table, event: &MouseDownEvent, window, cx| {
                    cx.stop_propagation();
                    window.focus(&table.focus_handle(cx), cx);
                    table.delegate().core.borrow_mut().selection.click_cell(
                        view_row,
                        data_col,
                        event.modifiers.shift,
                        event.modifiers.control || event.modifiers.platform,
                    );
                    sync_table_focus_from_selection(table, cx);
                }),
            )
            .on_mouse_move(cx.listener(move |table, event: &MouseMoveEvent, _, cx| {
                let is_cell_drag = table.delegate().core.borrow().selection.drag_mode == DragMode::Cells;
                if is_cell_drag {
                    if event.dragging() {
                        let moved = table
                            .delegate()
                            .core
                            .borrow_mut()
                            .selection
                            .drag_to_cell(view_row, data_col);
                        if moved {
                            sync_table_focus_from_selection(table, cx);
                        }
                    } else {
                        table.delegate().core.borrow_mut().selection.end_drag();
                    }
                }
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |table, event: &MouseDownEvent, window, cx| {
                    cx.stop_propagation();
                    window.focus(&table.focus_handle(cx), cx);
                    let need_select = !table.delegate().core.borrow().selection.is_selected(view_row, data_col);
                    if need_select {
                        table
                            .delegate()
                            .core
                            .borrow_mut()
                            .selection
                            .select_single(view_row, data_col);
                        sync_table_focus_from_selection(table, cx);
                    }
                    let open_menu = table.delegate().on_open_cell_menu.clone();
                    let pane = table.delegate().pane;
                    open_menu(pane, event.position, window, cx);
                }),
            )
            .into_any_element()
    }

    fn cell_label(&self, view_row: usize, col: usize, _: &GpuiApp) -> Option<SharedString> {
        let core = self.core.borrow();
        let row = core.source_row(view_row)?;
        if col == 0 {
            core.data.row_side_gutter_label(row, self.pane).map(Into::into)
        } else {
            let source_col = core.source_col(col - 1)?;
            Some(core.cell_copy_value(row, source_col, self.pane.default_copy_mode()).into())
        }
    }

    fn render_empty(&mut self, _: &mut Window, cx: &mut Context<TableState<Self>>) -> impl IntoElement {
        let message = {
            let core = self.core.borrow();
            if core.only_diffs && core.data.rows() > 0 {
                "当前范围没有差异单元格，关闭「只看差异」可查看全部匹配行"
            } else if core.data.rows() > 0 && core.active_filter_count() > 0 {
                "当前筛选条件无匹配数据行"
            } else {
                "两个数据集均无数据行"
            }
        };
        div().size_full().flex().items_center().justify_center()
            .text_color(UiTheme::read(cx).colors.muted_foreground).child(message)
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

    fn set_folder(&mut self, dir: Option<PathBuf>, files: Vec<PathBuf>, window: &mut Window, cx: &mut GpuiApp) {
        self.dir = dir;
        self.files = files;
        self.select.update(cx, |select, cx| {
            select.set_value(None, window, cx);
            select.set_items(self.files.iter().enumerate().map(|(i, path)| {
                SelectItem::new(i.to_string(), file_name(path))
            }), cx);
        });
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

const UPDATE_REPO: &str = "fzxbl237/SasDataDiff";
const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Debug, PartialEq)]
struct ReleaseAsset {
    name: String,
    url: String,
    size: u64,
}

#[derive(Clone, Debug, PartialEq)]
struct ReleaseInfo {
    version: String,
    html_url: String,
    asset: Option<ReleaseAsset>,
}

#[derive(Clone, Debug, PartialEq)]
enum UpdatePhase {
    Idle,
    Checking,
    UpToDate,
    Available,
    Downloading,
    Installing,
    Failed(String),
}

#[derive(Clone, Debug)]
struct UpdateState {
    phase: UpdatePhase,
    release: Option<ReleaseInfo>,
    downloaded: u64,
    total: u64,
    dismissed: bool,
}

impl Default for UpdateState {
    fn default() -> Self {
        Self {
            phase: UpdatePhase::Idle,
            release: None,
            downloaded: 0,
            total: 0,
            dismissed: false,
        }
    }
}

impl UpdateState {
    fn busy(&self) -> bool {
        matches!(
            self.phase,
            UpdatePhase::Checking | UpdatePhase::Downloading | UpdatePhase::Installing
        )
    }

    fn progress_percent(&self) -> u32 {
        let total = self.total.max(1);
        ((self.downloaded.min(total) * 100) / total) as u32
    }
}

fn parse_version(tag: &str) -> (Vec<u64>, bool) {
    let trimmed = tag.trim().trim_start_matches(['v', 'V']);
    let (core, prerelease) = match trimmed.split_once('-') {
        Some((core, pre)) => (core, !pre.is_empty()),
        None => (trimmed, false),
    };
    let numbers = core
        .split('.')
        .map(|part| part.trim().parse::<u64>().unwrap_or(0))
        .collect();
    (numbers, prerelease)
}

fn is_newer_version(candidate: &str, current: &str) -> bool {
    let (left, left_pre) = parse_version(candidate);
    let (right, right_pre) = parse_version(current);
    let len = left.len().max(right.len());
    for index in 0..len {
        let a = left.get(index).copied().unwrap_or(0);
        let b = right.get(index).copied().unwrap_or(0);
        if a != b {
            return a > b;
        }
    }
    !left_pre && right_pre
}

fn pick_release_asset(assets: &[serde_json::Value]) -> Option<ReleaseAsset> {
    let parsed: Vec<ReleaseAsset> = assets
        .iter()
        .filter_map(|asset| {
            let name = asset.get("name")?.as_str()?.to_owned();
            let url = asset.get("browser_download_url")?.as_str()?.to_owned();
            let size = asset.get("size").and_then(serde_json::Value::as_u64).unwrap_or(0);
            Some(ReleaseAsset { name, url, size })
        })
        .collect();
    let lower = |asset: &ReleaseAsset| asset.name.to_ascii_lowercase();
    parsed
        .iter()
        .find(|asset| {
            let name = lower(asset);
            name.ends_with(".zip") && name.contains("windows")
        })
        .or_else(|| parsed.iter().find(|asset| lower(asset).ends_with(".zip")))
        .or_else(|| parsed.iter().find(|asset| lower(asset).ends_with(".exe")))
        .cloned()
}

fn parse_release_json(body: &str) -> Result<ReleaseInfo, String> {
    let value: serde_json::Value =
        serde_json::from_str(body).map_err(|error| format!("解析更新信息失败：{error}"))?;
    let tag = value
        .get("tag_name")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| "更新信息缺少版本号".to_owned())?;
    let version = tag.trim().trim_start_matches(['v', 'V']).to_owned();
    if version.is_empty() {
        return Err("更新信息中的版本号为空".into());
    }
    let html_url = value
        .get("html_url")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let asset = value
        .get("assets")
        .and_then(serde_json::Value::as_array)
        .and_then(|assets| pick_release_asset(assets));
    Ok(ReleaseInfo {
        version,
        html_url,
        asset,
    })
}

fn github_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(30))
        .build()
}

fn github_get(agent: &ureq::Agent, url: &str) -> ureq::Request {
    let mut request = agent
        .get(url)
        .set("User-Agent", concat!("SasDataDiff/", env!("CARGO_PKG_VERSION")))
        .set("Accept", "application/vnd.github+json");
    if let Ok(token) = std::env::var("SASDATADIFF_GITHUB_TOKEN") {
        let token = token.trim();
        if !token.is_empty() {
            request = request.set("Authorization", &format!("Bearer {token}"));
        }
    }
    request
}

fn github_error_message(error: ureq::Error) -> String {
    match error {
        ureq::Error::Status(404, _) => {
            "未找到 Release 发布（若仓库为私有，请设置环境变量 SASDATADIFF_GITHUB_TOKEN）".into()
        }
        ureq::Error::Status(403, _) => "GitHub API 访问受限或触发限流，请稍后重试".into(),
        ureq::Error::Status(code, _) => format!("GitHub 返回错误状态 {code}"),
        other => format!("网络请求失败：{other}"),
    }
}

fn fetch_latest_release() -> Result<ReleaseInfo, String> {
    let url = format!("https://api.github.com/repos/{UPDATE_REPO}/releases/latest");
    let response = github_get(&github_agent(), &url)
        .timeout(Duration::from_secs(30))
        .call()
        .map_err(github_error_message)?;
    let body = response
        .into_string()
        .map_err(|error| format!("读取更新信息失败：{error}"))?;
    parse_release_json(&body)
}

fn update_temp_dir() -> PathBuf {
    std::env::temp_dir().join("sas-data-diff-update")
}

fn download_asset(asset: &ReleaseAsset, progress: &AtomicU64) -> Result<PathBuf, String> {
    let dir = update_temp_dir();
    std::fs::create_dir_all(&dir).map_err(|error| format!("无法创建临时目录：{error}"))?;
    let file_name = Path::new(&asset.name)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("update.bin");
    let destination = dir.join(file_name);
    let response = github_get(&github_agent(), &asset.url)
        .call()
        .map_err(github_error_message)?;
    let expected = response
        .header("Content-Length")
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|length| *length > 0)
        .unwrap_or(asset.size);
    let mut reader = response.into_reader();
    let mut file = File::create(&destination).map_err(|error| format!("无法创建下载文件：{error}"))?;
    let mut buffer = vec![0u8; 64 * 1024];
    let mut downloaded = 0u64;
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| format!("下载更新失败：{error}"))?;
        if read == 0 {
            break;
        }
        file.write_all(&buffer[..read])
            .map_err(|error| format!("写入下载文件失败：{error}"))?;
        downloaded += read as u64;
        progress.store(downloaded, Ordering::Relaxed);
    }
    file.flush().map_err(|error| format!("保存下载文件失败：{error}"))?;
    if expected > 0 && downloaded != expected {
        let _ = std::fs::remove_file(&destination);
        return Err(format!("下载文件不完整（{downloaded} / {expected} 字节）"));
    }
    Ok(destination)
}

fn stage_executable(downloaded: &Path, expected_name: &str) -> Result<PathBuf, String> {
    let extension = downloaded
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    // A direct download can already be named sas-data-diff.exe.
    let dir = downloaded.with_file_name("staged");
    std::fs::create_dir_all(&dir).map_err(|error| format!("无法创建更新暂存目录：{error}"))?;
    let staged = dir.join(if cfg!(windows) { "sas-data-diff.exe" } else { "sas-data-diff" });
    let _ = std::fs::remove_file(&staged);
    if extension == "zip" {
        extract_executable_from_zip(downloaded, expected_name, &staged)?;
    } else {
        std::fs::copy(downloaded, &staged).map_err(|error| format!("准备更新文件失败：{error}"))?;
    }
    Ok(staged)
}

fn extract_executable_from_zip(
    archive_path: &Path,
    expected_name: &str,
    destination: &Path,
) -> Result<(), String> {
    let file = File::open(archive_path).map_err(|error| format!("无法打开更新包：{error}"))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|error| format!("无法解析更新包：{error}"))?;
    let mut exact: Option<usize> = None;
    let mut fallback: Option<usize> = None;
    for index in 0..archive.len() {
        let Ok(entry) = archive.by_index(index) else { continue };
        if entry.is_dir() {
            continue;
        }
        let name = entry.name().to_owned();
        let Some(file_name) = Path::new(&name).file_name().and_then(|part| part.to_str()) else {
            continue;
        };
        if file_name.eq_ignore_ascii_case(expected_name) {
            exact = Some(index);
            break;
        }
        if fallback.is_none() && file_name.to_ascii_lowercase().ends_with(".exe") {
            fallback = Some(index);
        }
    }
    let index = exact
        .or(fallback)
        .ok_or_else(|| "更新包中未找到可执行文件".to_owned())?;
    let mut entry = archive
        .by_index(index)
        .map_err(|error| format!("无法读取更新包内容：{error}"))?;
    let mut output = File::create(destination).map_err(|error| format!("无法写入新版本程序：{error}"))?;
    std::io::copy(&mut entry, &mut output).map_err(|error| format!("解压新版本程序失败：{error}"))?;
    Ok(())
}

fn old_binary_path(current: &Path) -> PathBuf {
    let mut path = current.as_os_str().to_os_string();
    path.push(".old");
    PathBuf::from(path)
}

fn cleanup_old_binary() {
    if let Ok(current) = std::env::current_exe() {
        let _ = std::fs::remove_file(old_binary_path(&current));
    }
}

fn install_update(staged: &Path) -> Result<(), String> {
    let current = std::env::current_exe().map_err(|error| format!("无法定位当前程序：{error}"))?;
    let old = old_binary_path(&current);
    let _ = std::fs::remove_file(&old);
    std::fs::rename(&current, &old).map_err(|error| format!("无法备份当前程序：{error}"))?;
    if let Err(error) = std::fs::copy(staged, &current) {
        let _ = std::fs::rename(&old, &current);
        return Err(format!("写入新版本程序失败：{error}"));
    }
    match std::process::Command::new(&current).spawn() {
        Ok(_) => Ok(()),
        Err(error) => {
            let _ = std::fs::remove_file(&current);
            let _ = std::fs::rename(&old, &current);
            Err(format!("启动新版本失败：{error}"))
        }
    }
}

fn open_in_browser(url: &str) {
    if url.is_empty() {
        return;
    }
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("cmd").args(["/C", "start", "", url]).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(url).spawn();
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.0} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn update_title_button(
    state: &UpdateState,
    colors: &gpuicn::UiColors,
    check: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
    install: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
    retry: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
) -> AnyElement {
    match &state.phase {
        UpdatePhase::Available => {
            let version = state.release.as_ref().map(|release| release.version.clone()).unwrap_or_default();
            Button::new("update-title-install")
                .size(ButtonSize::Xs)
                .variant(ButtonVariant::Default)
                .aria_label("安装新版本")
                .label(format!("更新到 v{version}"))
                .on_click(install)
                .into_any_element()
        }
        UpdatePhase::Downloading => {
            let percent = state.progress_percent();
            Button::new("update-title-downloading")
                .size(ButtonSize::Xs)
                .variant(ButtonVariant::Outline)
                .disabled(true)
                .aria_label("正在下载更新")
                .label(format!("下载中 {percent}%"))
                .into_any_element()
        }
        UpdatePhase::Installing => Button::new("update-title-installing")
            .size(ButtonSize::Xs)
            .variant(ButtonVariant::Outline)
            .disabled(true)
            .aria_label("正在安装更新")
            .label("正在安装…")
            .into_any_element(),
        UpdatePhase::Checking => Button::new("update-title-checking")
            .size(ButtonSize::Xs)
            .variant(ButtonVariant::Ghost)
            .disabled(true)
            .aria_label("正在检查更新")
            .label("检查更新中…")
            .into_any_element(),
        UpdatePhase::UpToDate => div()
            .flex_shrink_0()
            .mr(px(4.))
            .text_xs()
            .text_color(colors.muted_foreground)
            .child("已是最新版本")
            .into_any_element(),
        UpdatePhase::Failed(_) => Button::new("update-title-retry")
            .size(ButtonSize::Xs)
            .variant(ButtonVariant::Outline)
            .aria_label("重试更新")
            .label("重试更新")
            .on_click(retry)
            .into_any_element(),
        UpdatePhase::Idle => Button::new("update-title-check")
            .size(ButtonSize::Xs)
            .variant(ButtonVariant::Ghost)
            .aria_label("检查更新")
            .label("检查更新")
            .on_click(check)
            .into_any_element(),
    }
}

fn update_banner(
    state: &UpdateState,
    colors: &gpuicn::UiColors,
    install: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
    retry: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
    dismiss: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
    open_page: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
) -> Option<AnyElement> {
    let visible = match &state.phase {
        UpdatePhase::Available => !state.dismissed,
        UpdatePhase::Downloading | UpdatePhase::Installing | UpdatePhase::Failed(_) => true,
        UpdatePhase::Idle | UpdatePhase::Checking | UpdatePhase::UpToDate => false,
    };
    if !visible {
        return None;
    }
    let version = state
        .release
        .as_ref()
        .map(|release| release.version.clone())
        .unwrap_or_default();
    let row = div()
        .flex()
        .items_center()
        .gap(px(10.))
        .px(px(12.))
        .py(px(8.))
        .rounded(px(8.))
        .border_1()
        .border_color(colors.border)
        .bg(colors.muted)
        .text_sm();
    let content = match &state.phase {
        UpdatePhase::Available => row
            .child(
                div()
                    .font_weight(FontWeight::MEDIUM)
                    .child(format!("发现新版本 v{version}（当前 v{CURRENT_VERSION}）")),
            )
            .child(div().flex_1())
            .child(
                Button::new("update-banner-install")
                    .size(ButtonSize::Xs)
                    .variant(ButtonVariant::Default)
                    .aria_label("立即更新")
                    .label("立即更新")
                    .on_click(install),
            )
            .child(
                Button::new("update-banner-dismiss")
                    .size(ButtonSize::Xs)
                    .variant(ButtonVariant::Ghost)
                    .aria_label("忽略此更新")
                    .label("忽略")
                    .on_click(dismiss),
            ),
        UpdatePhase::Downloading => {
            let percent = state.progress_percent();
            let bar_width = 200.0 * percent as f32 / 100.0;
            row.child(div().flex_shrink_0().child(format!("正在下载更新 v{version}…")))
                .child(div().flex_1())
                .child(
                    div()
                        .flex_shrink_0()
                        .w(px(200.))
                        .h(px(4.))
                        .rounded(px(2.))
                        .bg(colors.border)
                        .child(div().h(px(4.)).rounded(px(2.)).bg(colors.primary).w(px(bar_width))),
                )
                .child(
                    div()
                        .flex_shrink_0()
                        .text_xs()
                        .text_color(colors.muted_foreground)
                        .child(format!(
                            "{percent}% · {} / {}",
                            format_bytes(state.downloaded),
                            format_bytes(state.total)
                        )),
                )
        }
        UpdatePhase::Installing => {
            row.child(div().font_weight(FontWeight::MEDIUM).child("下载完成，正在重启并应用更新…"))
        }
        UpdatePhase::Failed(error) => {
            let has_release = state.release.is_some();
            row.child(
                div()
                    .flex_1()
                    .min_w_0()
                    .text_color(colors.destructive)
                    .child(format!("更新失败：{error}")),
            )
            .child(
                Button::new("update-banner-retry")
                    .size(ButtonSize::Xs)
                    .variant(ButtonVariant::Outline)
                    .aria_label("重试更新")
                    .label("重试")
                    .on_click(retry),
            )
            .when(has_release, |element| {
                element.child(
                    Button::new("update-banner-release")
                        .size(ButtonSize::Xs)
                        .variant(ButtonVariant::Ghost)
                        .aria_label("打开发布页面")
                        .label("打开发布页")
                        .on_click(open_page),
                )
            })
            .child(
                Button::new("update-banner-close")
                    .size(ButtonSize::Xs)
                    .variant(ButtonVariant::Ghost)
                    .aria_label("关闭更新提示")
                    .label("关闭")
                    .on_click(dismiss),
            )
        }
        _ => return None,
    };
    Some(content.into_any_element())
}

struct GridViews {
    core: Rc<RefCell<GridCore>>,
    unified: Entity<TableState<Grid>>,
    split_left: Entity<TableState<Grid>>,
    split_right: Entity<TableState<Grid>>,
    _subs: [Subscription; 3],
}

impl GridViews {
    fn refresh_all(&self, cx: &mut GpuiApp) {
        self.unified.update(cx, |t, cx| t.refresh(cx));
        self.split_left.update(cx, |t, cx| t.refresh(cx));
        self.split_right.update(cx, |t, cx| t.refresh(cx));
    }

    fn notify_all(&self, cx: &mut GpuiApp) {
        self.unified.update(cx, |_, cx| cx.notify());
        self.split_left.update(cx, |_, cx| cx.notify());
        self.split_right.update(cx, |_, cx| cx.notify());
    }

    fn sync_focus_for(&self, mode: DiffViewMode, active_pane: GridPane, cx: &mut GpuiApp) {
        match mode {
            DiffViewMode::Unified => {
                self.unified.update(cx, sync_table_focus_from_selection);
            }
            DiffViewMode::Split => {
                let (active, peer) = if active_pane == GridPane::SplitRight {
                    (&self.split_right, &self.split_left)
                } else {
                    (&self.split_left, &self.split_right)
                };
                active.update(cx, sync_table_focus_from_selection);
                peer.update(cx, clear_table_focus_only);
            }
        }
    }

    fn reveal(&self, mode: DiffViewMode, pane: GridPane, row: usize, col: usize, cx: &mut GpuiApp) {
        self.sync_focus_for(mode, pane, cx);
        let scroll = |table: &mut TableState<Grid>, cx: &mut Context<TableState<Grid>>| {
            table.scroll_to_row(row, cx);
            table.scroll_to_col(col + 1, cx); // Column zero is the fixed row gutter.
        };
        match mode {
            DiffViewMode::Unified => self.unified.update(cx, scroll),
            DiffViewMode::Split => {
                self.split_left.update(cx, scroll);
                self.split_right.update(cx, scroll);
            }
        }
    }

    fn active_table(&self, mode: DiffViewMode, active_pane: GridPane) -> &Entity<TableState<Grid>> {
        match mode {
            DiffViewMode::Unified => &self.unified,
            DiffViewMode::Split => {
                if active_pane == GridPane::SplitRight {
                    &self.split_right
                } else {
                    &self.split_left
                }
            }
        }
    }

    fn focused_pane(&self, mode: DiffViewMode, window: &Window, cx: &GpuiApp) -> Option<GridPane> {
        match mode {
            DiffViewMode::Unified => self
                .unified
                .focus_handle(cx)
                .is_focused(window)
                .then_some(GridPane::Unified),
            DiffViewMode::Split => {
                if self.split_left.focus_handle(cx).is_focused(window) {
                    Some(GridPane::SplitLeft)
                } else if self.split_right.focus_handle(cx).is_focused(window) {
                    Some(GridPane::SplitRight)
                } else {
                    None
                }
            }
        }
    }
}

struct CellContextMenu {
    pane: GridPane,
    anchor: Point<Pixels>,
    count: usize,
    selected_cols: usize,
    has_left: bool,
    has_right: bool,
}

enum ChooserMode {
    Visibility,
    Keys(Vec<String>),
    Metadata { variables: bool, differences: bool },
    Batch { issues_only: bool, use_keys: bool },
}

struct ColumnChooserPopup {
    mode: ChooserMode,
    page: usize,
    anchor: Point<Pixels>,
    search: String,
    search_input: Entity<InputState>,
    scroll_handle: ScrollHandle,
}

#[derive(Default)]
struct CompareState {
    generation: u64,
    // None means idle; an empty list is a pending switch to automatic alignment.
    pending_keys: Option<Vec<String>>,
    reading_files: bool,
}

impl CompareState {
    fn running(&self) -> bool {
        self.pending_keys.is_some()
    }

    fn keys<'a>(&'a self, installed: &'a [String]) -> &'a [String] {
        self.pending_keys.as_deref().unwrap_or(installed)
    }

    fn begin(&mut self, edit: Option<Vec<String>>, installed: &[String]) -> u64 {
        self.generation += 1;
        // A key edit may reuse the grid unless it supersedes a file refresh.
        self.reading_files = edit.is_none() || (self.running() && self.reading_files);
        self.pending_keys = Some(edit.unwrap_or_else(|| self.keys(installed).to_vec()));
        self.generation
    }

    fn finish(&mut self, generation: u64) -> bool {
        self.generation == generation && self.pending_keys.take().is_some()
    }
}

#[derive(Clone, Default)]
struct BatchOptions {
    tolerance: f64,
    keys: Vec<String>,
}

#[derive(Default)]
struct BatchState {
    task: Option<Task<()>>,
    options: BatchOptions,
    results: Vec<Arc<BatchResult>>,
    total: usize,
    message: String,
}

impl BatchState {
    fn complete(&self) -> bool {
        self.task.is_none() && self.total > 0 && self.results.len() == self.total
    }
}

struct BatchPair {
    paths: [Option<PathBuf>; 2],
    ambiguous: bool,
}

impl BatchPair {
    fn name(&self) -> String {
        self.paths.iter().flatten().next().map(|p| file_name(p)).unwrap_or_default()
    }

    fn stamps(&self) -> [Option<FileStamp>; 2] {
        self.paths.each_ref().map(|p| p.as_deref().and_then(file_stamp))
    }

    fn compare(&self, options: &BatchOptions) -> Result<DiffData, String> {
        let [Some(left), Some(right)] = &self.paths else { return Err("缺少配对文件".into()) };
        let left = load_dataset(left).map_err(|e| format!("左侧：{e}"))?;
        let right = load_dataset(right).map_err(|e| format!("右侧：{e}"))?;
        Ok(DiffData::build_configured(left, right, options.tolerance, HashSet::new(), options.keys.clone()))
    }
}

// Retain counts and property differences, not the datasets for an entire directory.
#[derive(Debug, PartialEq, Eq)]
struct ComparisonStats {
    rows: [usize; 2],
    cols: [usize; 2],
    changed_rows: usize,
    extra_rows: [usize; 2],
    extra_cols: [usize; 2],
    changed_cells: usize,
    diff_count: usize,
    fields: usize,
    variables: usize,
    properties: Vec<[String; 4]>,
    warning: String,
    status: &'static str,
}

impl ComparisonStats {
    fn from_data(data: &DiffData) -> Self {
        let report = &data.properties;
        let mut properties = Vec::new();
        if report.present == [true, true] {
            let mut add = |name: &str, present: [bool; 2], fields: &[Property]| {
                for p in fields.iter().filter(|p| present != [true, true] || p.differs()) {
                    let value = |i: usize| match (&p.values[i], present[i]) {
                        (_, false) => "[不存在]".to_owned(),
                        (None, true) => "[未设置]".to_owned(),
                        (Some(s), true) => s.clone(),
                    };
                    properties.push([name.to_owned(), p.label.to_owned(), value(0), value(1)]);
                }
            };
            add("", report.present, &report.dataset);
            for v in report.variables.iter().filter(|v| v.differs()) {
                add(&v.name, v.present, &v.fields);
            }
        }
        let status = if data.diff_count > 0 || data.left_only_rows + data.right_only_rows > 0
            || data.left_only_cols + data.right_only_cols > 0 {
            "数据差异"
        } else if !data.has_visible_shared_columns() {
            "无可比列"
        } else if report.has_changes() {
            "仅属性差异"
        } else {
            data.agreement_label().unwrap_or("未比较")
        };
        Self {
            rows: [data.left.rows, data.right.rows], cols: [data.left.names.len(), data.right.names.len()],
            changed_rows: data.changed_rows, extra_rows: [data.left_only_rows, data.right_only_rows],
            extra_cols: [data.left_only_cols, data.right_only_cols], changed_cells: data.changed_cells,
            diff_count: data.diff_count, fields: report.changed_fields, variables: report.changed_variables,
            properties, warning: data.key_report.warning().unwrap_or_default(), status,
        }
    }

    fn has_issue(&self) -> bool {
        self.diff_count > 0 || self.fields + self.variables > 0 || !self.warning.is_empty()
            || self.extra_rows != [0, 0] || self.extra_cols != [0, 0] || self.status == "无可比列"
    }
}

struct BatchResult {
    pair: BatchPair,
    stamps: [Option<FileStamp>; 2],
    // A file without a counterpart is listed, not read as a table of deleted/added cells.
    outcome: Result<Option<ComparisonStats>, String>,
}

impl BatchResult {
    fn run(pair: BatchPair, options: &BatchOptions) -> Self {
        let stamps = pair.stamps();
        let outcome = if pair.ambiguous {
            Err("同一目录有多个忽略大小写后同名的文件，未自动配对".into())
        } else if pair.paths.iter().any(Option::is_none) {
            Ok(None)
        } else {
            pair.compare(options).and_then(|data| {
                if stamps.contains(&None) || stamps != pair.stamps() {
                    return Err("比较期间文件发生变化，请重新比较".into());
                }
                Ok(Some(ComparisonStats::from_data(&data)))
            })
        };
        Self { pair, stamps, outcome }
    }

    fn status(&self) -> &'static str {
        match &self.outcome {
            Ok(Some(stats)) => stats.status,
            Ok(None) if self.pair.paths[0].is_some() => "仅左文件",
            Ok(None) => "仅右文件",
            Err(_) => "失败",
        }
    }

    fn note(&self) -> &str {
        match &self.outcome {
            Ok(Some(stats)) => &stats.warning,
            Ok(None) => "未找到同名文件",
            Err(e) => e,
        }
    }

    fn has_issue(&self) -> bool {
        !matches!(&self.outcome, Ok(Some(stats)) if !stats.has_issue())
    }
}

fn pair_sas_files(files: [Vec<PathBuf>; 2]) -> Vec<BatchPair> {
    let mut by_name = std::collections::BTreeMap::<String, [Vec<PathBuf>; 2]>::new();
    for (side, files) in files.into_iter().enumerate() {
        for path in files {
            by_name.entry(file_name(&path).to_lowercase()).or_default()[side].push(path);
        }
    }
    let mut pairs = Vec::new();
    for group in by_name.into_values() {
        if group.iter().any(|paths| paths.len() > 1) {
            for (side, files) in group.into_iter().enumerate() {
                for file in files {
                    let mut paths = [None, None];
                    paths[side] = Some(file);
                    pairs.push(BatchPair { paths, ambiguous: true });
                }
            }
        } else {
            pairs.push(BatchPair { paths: group.map(|mut paths| paths.pop()), ambiguous: false });
        }
    }
    pairs
}

// Stream worksheet rows directly into the ZIP so large comparisons don't retain a second
// copy of the data. Only the three fixed, trusted sheet names are used in XML attributes.
mod xlsx {
    use std::{
        fmt::Write as _, fs::File, io::{self, Write as _}, path::{Path, PathBuf},
        time::SystemTime,
    };
    use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    pub(super) enum Tab { Summary, Cells, Properties }

    impl Tab {
        fn name(self) -> &'static str {
            match self {
                Self::Summary => "汇总",
                Self::Cells => "单元格差异",
                Self::Properties => "属性差异",
            }
        }

        fn columns(self) -> &'static [(&'static str, u8)] {
            match self {
                Self::Summary => &[
                    ("左侧文件", 30), ("右侧文件", 30), ("状态", 23), ("差异格", 14), ("值变更格", 14),
                    ("范围内行数", 16), ("可见列数", 14), ("变更行", 12), ("仅左行", 12), ("仅右行", 12),
                    ("仅左列", 12), ("仅右列", 12), ("数据集属性差异", 20), ("差异变量数", 16),
                    ("左源行数", 14), ("右源行数", 14), ("左源列数", 14), ("右源列数", 14),
                    ("数值容差", 18), ("主键", 25), ("比较范围", 54), ("提示或错误", 65),
                ],
                Self::Cells => &[
                    ("左侧文件", 30), ("右侧文件", 30), ("左源行号", 14), ("右源行号", 14),
                    ("变量名", 24), ("差异类型", 14), ("左值", 32), ("右值", 32),
                    ("左值类型", 16), ("右值类型", 16), ("左显示值", 28), ("右显示值", 28),
                ],
                Self::Properties => &[
                    ("左侧文件", 30), ("右侧文件", 30), ("层级", 14), ("变量名", 24),
                    ("属性", 26), ("左值", 36), ("右值", 36),
                ],
            }
        }
    }

    pub(super) enum Value<'a> { Text(&'a str), Count(Option<usize>) }

    // Inline strings keep identifiers, raw SAS precision and formula-like text intact.
    fn text(xml: &mut String, value: &str) -> io::Result<()> {
        let mut units = 0;
        for (i, c) in value.char_indices() {
            units += c.len_utf16();
            if units > 32_767 {
                return Err(io::Error::other("单元格文本超过 Excel 的 32767 字符限制，未截断或保存"));
            }
            match c {
                '&' => xml.push_str("&amp;"),
                '<' => xml.push_str("&lt;"),
                '>' => xml.push_str("&gt;"),
                '\r' => xml.push_str("&#13;"),
                '\n' | '\t' => xml.push(c),
                '\0'..='\u{1f}' | '\u{fffe}' | '\u{ffff}' => write!(xml, "_x{:04X}_", c as u32).unwrap(),
                '_' if value.as_bytes().get(i..i + 7).is_some_and(|s| {
                    s[1] == b'x' && s[2..6].iter().all(u8::is_ascii_hexdigit) && s[6] == b'_'
                }) => xml.push_str("_x005F_"),
                _ => xml.push(c),
            }
        }
        Ok(())
    }

    const MAIN: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
    const REL: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const RELS: &str = r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">"#;
    const STYLES: &str = r#"<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
        <fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font></fonts>
        <fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF215776"/><bgColor indexed="64"/></patternFill></fill></fills>
        <borders count="1"><border/></borders>
        <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
        <cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/></cellXfs>
        <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>"#;

    pub(super) struct Book {
        zip: ZipWriter<File>,
        sheets: Vec<(Tab, usize, usize)>,
        row: usize,
        bytes: usize,
        xml: String,
    }

    impl Book {
        fn start(&mut self, path: &str) -> io::Result<()> {
            let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            self.zip.start_file(path, options)?;
            Ok(())
        }

        fn end_sheet(&mut self) -> io::Result<()> {
            if let Some(&(tab, _, _)) = self.sheets.last() {
                let end = (b'A' + tab.columns().len() as u8 - 1) as char;
                write!(self.zip, r#"</sheetData><autoFilter ref="A1:{end}{}"/></worksheet>"#, self.row)?;
            }
            Ok(())
        }

        pub(super) fn sheet(&mut self, tab: Tab) -> io::Result<()> {
            self.end_sheet()?;
            let id = self.sheets.len() + 1;
            let part = self.sheets.last().filter(|s| s.0 == tab).map_or(1, |s| s.2 + 1);
            self.start(&format!("xl/worksheets/sheet{id}.xml"))?;
            self.sheets.push((tab, id, part));
            self.row = 0;
            self.bytes = 0;
            write!(self.zip, r#"<worksheet xmlns="{MAIN}"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><cols>"#)?;
            for (i, (_, width)) in tab.columns().iter().enumerate() {
                let n = i + 1;
                write!(self.zip, r#"<col min="{n}" max="{n}" width="{width}" customWidth="1"/>"#)?;
            }
            self.zip.write_all(b"</cols><sheetData>")?;
            let header: Vec<_> = tab.columns().iter().map(|&(name, _)| Value::Text(name)).collect();
            self.row(&header)
        }

        pub(super) fn row(&mut self, values: &[Value<'_>]) -> io::Result<()> {
            let tab = self.sheets.last().unwrap().0;
            debug_assert_eq!(values.len(), tab.columns().len());
            // Leave room for the header and keep ZIP entries below the 32-bit size limit.
            if self.row >= 1_048_576 || self.bytes >= 3_000_000_000 {
                self.sheet(tab)?;
            }
            self.row += 1;
            let row = self.row;
            let xml = &mut self.xml;
            xml.clear();
            write!(xml, r#"<row r="{row}">"#).unwrap();
            for (i, value) in values.iter().enumerate() {
                let col = (b'A' + i as u8) as char;
                match value {
                    Value::Count(None) => (),
                    Value::Count(Some(n)) => write!(xml, r#"<c r="{col}{row}"><v>{n}</v></c>"#).unwrap(),
                    Value::Text(s) => {
                        let style = if row == 1 { " s=\"1\"" } else { "" };
                        write!(xml, r#"<c r="{col}{row}"{style} t="inlineStr"><is><t xml:space="preserve">"#).unwrap();
                        text(xml, s).map_err(|e| io::Error::other(format!("{} {col}{row}：{e}", tab.name())))?;
                        xml.push_str("</t></is></c>");
                    }
                }
            }
            xml.push_str("</row>");
            self.bytes += xml.len();
            self.zip.write_all(xml.as_bytes())
        }

        fn finish(mut self) -> io::Result<()> {
            self.end_sheet()?;
            self.sheets.sort_by_key(|s| s.0);
            let mut types = String::from(r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
                <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
                <Default Extension="xml" ContentType="application/xml"/>
                <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
                <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>"#);
            let mut rels = format!(r#"{RELS}<Relationship Id="styles" Type="{REL}/styles" Target="styles.xml"/>"#);
            let mut workbook = format!(r#"<workbook xmlns="{MAIN}" xmlns:r="{REL}"><bookViews><workbookView/></bookViews><sheets>"#);
            for &(tab, id, part) in &self.sheets {
                let name = if part == 1 { tab.name().to_owned() } else { format!("{} {part}", tab.name()) };
                write!(workbook, r#"<sheet name="{name}" sheetId="{id}" r:id="rId{id}"/>"#).unwrap();
                write!(rels, r#"<Relationship Id="rId{id}" Type="{REL}/worksheet" Target="worksheets/sheet{id}.xml"/>"#).unwrap();
                write!(types, r#"<Override PartName="/xl/worksheets/sheet{id}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>"#).unwrap();
            }
            self.start("[Content_Types].xml")?;
            write!(self.zip, "{types}</Types>")?;
            self.start("_rels/.rels")?;
            write!(self.zip, r#"{RELS}<Relationship Id="rId1" Type="{REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>"#)?;
            self.start("xl/workbook.xml")?;
            write!(self.zip, "{workbook}</sheets></workbook>")?;
            self.start("xl/_rels/workbook.xml.rels")?;
            write!(self.zip, "{rels}</Relationships>")?;
            self.start("xl/styles.xml")?;
            self.zip.write_all(STYLES.as_bytes())?;
            self.zip.finish()?.sync_all()
        }
    }

    pub(super) fn save(path: &Path, write: impl FnOnce(&mut Book) -> io::Result<()>) -> io::Result<PathBuf> {
        let mut dest = path.to_owned();
        let implicit = path.extension().is_none();
        if implicit {
            dest.set_extension("xlsx");
        } else if !path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("xlsx")) {
            return Err(io::Error::other("请使用 .xlsx 扩展名"));
        }
        // Only an explicitly selected .xlsx path went through the native overwrite prompt.
        let original = super::file_stamp(&dest);
        if dest.try_exists()? && (implicit || original.is_none() || !dest.is_file()) {
            return Err(io::Error::other(format!("{} 已存在，请另选文件名", dest.display())));
        }
        let id = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_nanos();
        let temp = dest.with_file_name(format!(".sas-diff-{}-{id}.tmp", std::process::id()));
        let file = File::create_new(&temp)?;
        let result = (|| {
            let mut book = Book { zip: ZipWriter::new(file), sheets: Vec::new(), row: 0, bytes: 0, xml: String::new() };
            write(&mut book)?;
            book.finish()?;
            if super::file_stamp(&dest) != original || dest.try_exists()? != original.is_some() {
                return Err(io::Error::other("导出期间目标文件发生变化，请另选文件名"));
            }
            std::fs::rename(&temp, &dest)
        })();
        if let Err(error) = result {
            let _ = std::fs::remove_file(&temp);
            return Err(error);
        }
        Ok(dest)
    }
}

enum ReportSource {
    Current { view: Box<SearchSnapshot>, paths: [Option<PathBuf>; 2], expected: usize },
    Batch(Vec<Arc<BatchResult>>),
}

struct ExcelReport {
    options: BatchOptions,
    scope: String,
    source: ReportSource,
}

struct ReportEntry<'a> {
    names: [String; 2],
    status: &'a str,
    note: &'a str,
    stats: Option<&'a ComparisonStats>,
    dimensions: Option<(usize, usize)>,
}

impl ExcelReport {
    fn current(core: &GridCore, paths: [Option<PathBuf>; 2]) -> Self {
        Self {
            options: BatchOptions { tolerance: core.data.numeric_tolerance, keys: core.data.keys.clone() },
            scope: format!("当前视图 · {} 项筛选 · 隐藏 {} 列{} · 属性含隐藏列",
                core.active_filter_count(), core.data.hidden_column_count(), if core.only_diffs { " · 只看差异" } else { "" }),
            source: ReportSource::Current {
                view: Box::new(core.search_snapshot()), paths, expected: core.differences.len,
            },
        }
    }

    fn batch(batch: &BatchState) -> Option<Self> {
        batch.complete().then(|| Self {
            options: batch.options.clone(), scope: "整批 · 全部行列和属性".into(),
            source: ReportSource::Batch(batch.results.clone()),
        })
    }

    fn save(&self, path: &Path) -> std::io::Result<PathBuf> {
        xlsx::save(path, |book| self.write(book))
    }

    fn write(&self, book: &mut xlsx::Book) -> std::io::Result<()> {
        use std::io::Error;
        use xlsx::{Tab, Value::{Count, Text}};
        let names = |paths: &[Option<PathBuf>; 2]| paths.each_ref().map(|p| p.as_deref().map(file_name).unwrap_or_default());
        let mut entries = Vec::new();
        let mut current;
        book.sheet(Tab::Cells)?;
        match &self.source {
            ReportSource::Current { view, paths, expected } => {
                let files = names(paths);
                let data = &view.data;
                current = ComparisonStats::from_data(data);
                let (total, changed) = Self::write_cells(book, &files, data, view.rows.iter(), &view.cols)?;
                if total != *expected {
                    return Err(Error::other("明细数与当前差异索引不一致，请重新比较"));
                }
                current.diff_count = total;
                current.changed_cells = changed;
                current.changed_rows = 0;
                current.extra_rows = [0, 0];
                for row in view.rows.iter() {
                    match data.aligned_rows[row].diff {
                        RowDiff::Changed => current.changed_rows += 1,
                        RowDiff::LeftOnly => current.extra_rows[0] += 1,
                        RowDiff::RightOnly => current.extra_rows[1] += 1,
                        RowDiff::Same => (),
                    }
                }
                let status = if view.cols.is_empty() { "无可见列" }
                    else if view.rows.is_empty() && data.rows() > 0 { "无可见行" }
                    else if paths[1].is_none() { "仅左文件" }
                    else if paths[0].is_none() { "仅右文件" }
                    else if total == 0 && view.rows.len() < data.rows() { "范围内无差异格" }
                    else { current.status };
                entries.push(ReportEntry { names: files, status, note: &current.warning, stats: Some(&current),
                    dimensions: Some((view.rows.len(), view.cols.len())) });
            }
            ReportSource::Batch(results) => {
                for row in results {
                    let files = names(&row.pair.paths);
                    let stats = row.outcome.as_ref().ok().and_then(Option::as_ref);
                    if let Some(stats) = stats {
                        let stale = || Error::other(format!("{}：源文件或比较结果已变化，请重新批量比较", row.pair.name()));
                        if row.stamps != row.pair.stamps() { return Err(stale()); }
                        // No re-read is necessary for metadata-only differences or identical tables.
                        if stats.diff_count != 0 {
                            let data = row.pair.compare(&self.options)
                                .map_err(|e| Error::other(format!("{}：{e}，请重新批量比较", row.pair.name())))?;
                            if row.stamps != row.pair.stamps() || ComparisonStats::from_data(&data) != *stats {
                                return Err(stale());
                            }
                            let cols: Vec<_> = (0..data.columns.len()).collect();
                            let counts = Self::write_cells(book, &files, &data, 0..data.rows(), &cols)?;
                            if counts != (stats.diff_count, stats.changed_cells) { return Err(stale()); }
                        }
                    }
                    entries.push(ReportEntry {
                        names: files, status: row.status(), note: row.note(), stats,
                        dimensions: stats.map(|s| (s.rows[0] + s.extra_rows[1], s.cols[0] + s.extra_cols[1])),
                    });
                }
            }
        }
        book.sheet(Tab::Summary)?;
        let keys = if self.options.keys.is_empty() { "自动对齐".to_owned() } else { self.options.keys.join(" + ") };
        let tolerance = self.options.tolerance.to_string();
        for entry in &entries {
            let count = |f: fn(&ComparisonStats) -> usize| Count(entry.stats.map(f));
            book.row(&[
                Text(&entry.names[0]), Text(&entry.names[1]), Text(entry.status),
                count(|s| s.diff_count), count(|s| s.changed_cells), Count(entry.dimensions.map(|d| d.0)),
                Count(entry.dimensions.map(|d| d.1)), count(|s| s.changed_rows),
                count(|s| s.extra_rows[0]), count(|s| s.extra_rows[1]), count(|s| s.extra_cols[0]), count(|s| s.extra_cols[1]),
                count(|s| s.fields), count(|s| s.variables), count(|s| s.rows[0]), count(|s| s.rows[1]),
                count(|s| s.cols[0]), count(|s| s.cols[1]), Text(&tolerance), Text(&keys), Text(&self.scope), Text(entry.note),
            ])?;
        }
        book.sheet(Tab::Properties)?;
        for entry in entries {
            let Some(stats) = entry.stats else { continue };
            for [name, label, left, right] in &stats.properties {
                book.row(&[Text(&entry.names[0]), Text(&entry.names[1]),
                    Text(if name.is_empty() { "数据集" } else { "变量" }), Text(name), Text(label), Text(left), Text(right)])?;
            }
        }
        if let ReportSource::Batch(results) = &self.source {
            for row in results {
                if matches!(row.outcome, Ok(Some(_))) && row.stamps != row.pair.stamps() {
                    return Err(Error::other(format!("{}：导出期间文件已变化，请重新批量比较", row.pair.name())));
                }
            }
        }
        Ok(())
    }

    fn write_cells(
        book: &mut xlsx::Book, names: &[String; 2], data: &DiffData,
        rows: impl Iterator<Item = usize>, cols: &[usize],
    ) -> std::io::Result<(usize, usize)> {
        use xlsx::Value::{Count, Text};
        fn kind(cell: Option<&Cell>) -> &'static str {
            match cell {
                None => "不存在",
                Some(Cell::Missing(None)) => "缺失值",
                Some(Cell::Missing(Some(_))) => "特殊缺失值",
                Some(Cell::Text(_)) => "字符",
                Some(Cell::Bytes(_)) => "字节",
                Some(Cell::Number(_)) => "数值",
            }
        }
        let mut total = 0;
        let mut changed = 0;
        for row in rows {
            let pair = data.aligned_rows[row];
            if pair.diff == RowDiff::Same && data.left_only_cols + data.right_only_cols == 0 { continue; }
            for &col in cols {
                let diff = match data.cell_diff(row, col) {
                    CellDiff::Same => continue,
                    CellDiff::Changed => { changed += 1; "变更" }
                    CellDiff::LeftOnly => "仅左",
                    CellDiff::RightOnly => "仅右",
                };
                let (left, right) = data.cells(row, col);
                let (lf, rf) = data.column_formats(col);
                let display = |cell: Option<&Cell>, fmt: Option<&SasFormat>| match (cell, fmt) {
                    (Some(Cell::Number(n)), Some(fmt)) => fmt.format_number(*n),
                    _ => None,
                };
                let l = left.map(Cell::display).unwrap_or_else(|| "[不存在]".into());
                let r = right.map(Cell::display).unwrap_or_else(|| "[不存在]".into());
                book.row(&[
                    Text(&names[0]), Text(&names[1]), Count(pair.left.map(|n| n + 1)), Count(pair.right.map(|n| n + 1)),
                    Text(&data.columns[col].name), Text(diff), Text(&l), Text(&r), Text(kind(left)), Text(kind(right)),
                    Text(display(left, lf).as_deref().unwrap_or(&l)), Text(display(right, rf).as_deref().unwrap_or(&r)),
                ])?;
                total += 1;
            }
        }
        Ok((total, changed))
    }
}

#[derive(Default)]
enum ExportState {
    #[default]
    Idle,
    Choosing,
    Writing,
    Saved(PathBuf),
    Failed(String),
}

impl ExportState {
    fn busy(&self) -> bool {
        matches!(self, Self::Choosing | Self::Writing)
    }
}

// Only application preferences belong here, never file selections, grid data or filters.
#[derive(Clone, Debug, Default, PartialEq)]
struct Preferences {
    appearance: Appearance,
    view_mode: DiffViewMode,
    numeric_tolerance: f64,
    detail_hex_mode: bool,
    directories: [Option<PathBuf>; 2],
    window_size: Option<[u32; 2]>,
}

impl Preferences {
    fn valid_size([width, height]: [u32; 2]) -> bool {
        (660..=16384).contains(&width) && (500..=16384).contains(&height)
    }

    fn folder(path: &str) -> Option<PathBuf> {
        let dir = Path::new(path);
        if !dir.is_absolute() || path.chars().any(char::is_control) {
            return None;
        }
        // Never initiate a UNC or device path lookup from a settings file.
        #[cfg(windows)]
        if !matches!(dir.components().next(), Some(std::path::Component::Prefix(p))
            if matches!(p.kind(), std::path::Prefix::Disk(_) | std::path::Prefix::VerbatimDisk(_))) {
            return None;
        }
        Some(dir.to_owned())
    }

    fn from_json(value: &serde_json::Value) -> Self {
        let tolerance = &value["numeric_tolerance"];
        let numeric_tolerance = tolerance.as_str().and_then(|s| parse_numeric_tolerance(s).ok())
            .or_else(|| tolerance.as_f64().filter(|n| n.is_finite() && *n >= 0.0))
            .unwrap_or(0.0);
        Self {
            appearance: match value["appearance"].as_str() {
                Some("light") => Appearance::Light,
                Some("dark") => Appearance::Dark,
                _ => Appearance::System,
            },
            view_mode: if value["view_mode"] == "split" { DiffViewMode::Split } else { DiffViewMode::Unified },
            numeric_tolerance,
            detail_hex_mode: value["detail_hex_mode"].as_bool().unwrap_or(false),
            directories: std::array::from_fn(|i| value["directories"][i].as_str().and_then(Self::folder)),
            window_size: serde_json::from_value::<[u32; 2]>(value["window_size"].clone())
                .ok().filter(|size| Self::valid_size(*size)),
        }
    }

    fn json(&self) -> serde_json::Value {
        let dirs = self.directories.each_ref().map(|dir| dir.as_deref().and_then(Path::to_str)
            .filter(|path| Self::folder(path).is_some()));
        serde_json::json!({
            "schema": 1,
            "appearance": match self.appearance {
                Appearance::System => "system", Appearance::Light => "light", Appearance::Dark => "dark",
            },
            "view_mode": if self.view_mode == DiffViewMode::Split { "split" } else { "unified" },
            // Use Rust's round-trip decimal spelling even at a strict comparison boundary.
            "numeric_tolerance": self.numeric_tolerance.to_string(),
            "detail_hex_mode": self.detail_hex_mode,
            "directories": dirs,
            "window_size": self.window_size,
        })
    }
}

struct SettingsFile {
    path: PathBuf,
    saved_revision: std::sync::Mutex<u64>,
}

impl SettingsFile {
    const LIMIT: u64 = 256 * 1024;

    fn local_path() -> Option<PathBuf> {
        #[cfg(windows)]
        let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
        #[cfg(not(windows))]
        let base = std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from)
            .or_else(|| std::env::home_dir().map(|home| home.join(".config")));
        Some(base.filter(|dir| dir.is_absolute())?.join("SasDataDiff").join("settings.json"))
    }

    fn read(path: &Path) -> std::io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        File::open(path)?.take(Self::LIMIT + 1).read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    fn save(&self, revision: u64, prefs: &Preferences) -> std::io::Result<()> {
        // A background write can finish after a newer edit or the exit flush.
        let mut saved = self.saved_revision.lock().unwrap_or_else(|err| err.into_inner());
        if revision <= *saved { return Ok(()); }
        let bytes = serde_json::to_vec_pretty(&prefs.json())?;
        if bytes.len() as u64 > Self::LIMIT {
            return Err(std::io::Error::other("配置文件过大"));
        }
        if let Some(parent) = self.path.parent() { std::fs::create_dir_all(parent)?; }
        let id = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_nanos();
        let temp = self.path.with_file_name(format!(".settings-{}-{id}.tmp", std::process::id()));
        let mut file = File::create_new(&temp)?;
        let result = (|| {
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&temp, &self.path)
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(temp);
        } else {
            *saved = revision;
        }
        result
    }
}

#[derive(Default)]
struct SettingsStore {
    file: Option<Arc<SettingsFile>>,
    revision: u64,
    pending: Option<Task<()>>,
    notice: Option<&'static str>,
}

impl SettingsStore {
    fn load(path: Option<PathBuf>) -> (Preferences, Self) {
        let disabled = |message| (Preferences::default(), Self { notice: Some(message), ..Self::default() });
        let Some(path) = path else { return disabled("本地配置目录不可用，偏好仅本次有效") };
        let mut notice = None;
        let prefs = match SettingsFile::read(&path) {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Preferences::default(),
            Err(_) => return disabled("无法读取本地配置，偏好仅本次有效"),
            Ok(bytes) if bytes.len() as u64 > SettingsFile::LIMIT => return disabled("本地配置过大，已跳过读写"),
            Ok(bytes) => match serde_json::from_slice::<serde_json::Value>(&bytes) {
                Ok(value) if value.is_object() => {
                    if value.get("schema").is_some_and(|v| v.as_u64() != Some(1)) {
                        return disabled("本地配置版本不兼容，已跳过读写");
                    }
                    Preferences::from_json(&value)
                }
                _ => {
                    notice = Some("本地配置损坏，已使用默认值");
                    Preferences::default()
                }
            },
        };
        let file = SettingsFile { path, saved_revision: std::sync::Mutex::new(0) };
        (prefs, Self { file: Some(Arc::new(file)), notice, ..Self::default() })
    }

    fn schedule(&mut self, prefs: &Preferences, cx: &Context<App>) {
        let Some(file) = self.file.clone() else { return };
        self.revision += 1;
        let revision = self.revision;
        let prefs = prefs.clone();
        let background = cx.background_executor().clone();
        self.pending = Some(cx.spawn(async move |view, cx| {
            background.timer(Duration::from_millis(350)).await;
            let result = background.spawn(async move { file.save(revision, &prefs) }).await;
            let _ = view.update(cx, |this, cx| {
                if this.settings.revision == revision {
                    this.settings.notice = result.err().map(|_| "未能保存本地配置，请检查目录写入权限");
                    cx.notify();
                }
            });
        }));
    }

    fn flush(&mut self, prefs: &Preferences) {
        self.pending = None;
        if self.revision != 0 && let Some(file) = &self.file {
            let _ = file.save(self.revision, prefs);
        }
    }
}

struct App {
    prefs: Preferences,
    settings: SettingsStore,
    sides: [FileSide; 2],
    batch: BatchState,
    export: ExportState,
    _file_events: [Subscription; 2],
    _file_focus_events: [Subscription; 2],
    _theme_subscription: Subscription,
    _watch_task: Task<()>,
    grids: Option<GridViews>,
    active_pane: GridPane,
    split_scroll_v: Pixels,
    split_scroll_h: Pixels,
    selected_cell: Option<(usize, usize)>,
    cell_menu: Option<CellContextMenu>,
    column_chooser: Option<ColumnChooserPopup>,
    column_chooser_sub: Option<Subscription>,
    copy_feedback: Option<(u64, String)>,
    copy_feedback_gen: u64,
    filter_popup: Option<FilterPopup>,
    filter_sub: Option<Subscription>,
    search_input: Entity<InputState>,
    _search_sub: Subscription,
    _navigation_keys: Subscription,
    search_gen: Arc<AtomicU64>,
    searching: bool,
    pending_search: Option<(bool, gpui_kit::AnyWindowHandle)>,
    tolerance_input: Entity<InputState>,
    _tolerance_sub: Subscription,
    tolerance_error: Option<&'static str>,
    choosing_folder: bool,
    comparison: CompareState,
    compared_paths: (Option<PathBuf>, Option<PathBuf>),
    watched_stamps: (Option<FileStamp>, Option<FileStamp>),
    status: String,
    update: UpdateState,
}

impl App {
    fn new(window: &mut Window, cx: &mut Context<Self>, prefs: Preferences, settings: SettingsStore) -> Self {
        fix_table_selection_overlay(cx);
        let dimensions = |window: &Window| {
            let viewport = window.viewport_size();
            [f32::from(viewport.width).round() as u32, f32::from(viewport.height).round() as u32]
        };
        let mut last_size = dimensions(window);
        if let Some([width, height]) = prefs.window_size
            && !window.is_maximized() && !window.is_fullscreen()
            && let Some(display) = window.display(cx)
        {
            let bounds = display.visible_bounds();
            let origin = window.bounds().origin;
            let available = bounds.origin + point(bounds.size.width, bounds.size.height) - origin;
            window.resize(size(
                px(width as f32).min(available.x).max(px(660.)),
                px(height as f32).min(available.y).max(px(500.)),
            ));
        }
        cx.observe_window_bounds(window, move |this, window, cx| {
            let current = dimensions(window);
            if !window.is_maximized() && !window.is_fullscreen() && current != last_size
                && Preferences::valid_size(current)
            {
                last_size = current;
                if this.prefs.window_size != Some(current) {
                    this.prefs.window_size = Some(current);
                    this.settings.schedule(&this.prefs, cx);
                }
            }
        }).detach();
        cx.on_release(|this, _| this.settings.flush(&this.prefs)).detach();
        cx.on_app_quit(|this, _| {
            this.settings.flush(&this.prefs);
            std::future::ready(())
        }).detach();
        let _theme_subscription = cx.observe_global::<UiTheme>(|_, cx| {
            fix_table_selection_overlay(cx);
        });
        let sides = std::array::from_fn(|_| FileSide {
            dir: None,
            files: Vec::new(),
            select: cx.new(|cx| SelectState::new([], window, cx)),
        });
        let file_events = std::array::from_fn(|i| cx.subscribe_in(
            &sides[i].select, window, |this, _, event: &SelectEvent, window, cx| {
                if matches!(event, SelectEvent::Change(Some(_))) {
                    window.blur(cx);
                }
                let next = (
                    this.sides[0].selected(cx).cloned(),
                    this.sides[1].selected(cx).cloned(),
                );
                if next != this.compared_paths
                    || (this.grids.is_none() && !this.comparison.running() && (next.0.is_some() || next.1.is_some()))
                {
                    this.start_compare(window, cx);
                }
            },
        ));
        let file_focus_events = std::array::from_fn(|i| {
            let input = sides[i].select.read(cx).input().clone();
            cx.subscribe_in(&input, window, move |_, _, event: &InputEvent, window, cx| {
                if matches!(event, InputEvent::Focus) {
                    cx.defer_in(window, move |this, window, cx| {
                        if !this.sides[i].files.is_empty()
                            && this.sides[i].select.focus_handle(cx).is_focused(window)
                            && !this.sides[i].select.read(cx).is_open()
                        {
                            this.sides[i]
                                .select
                                .focus_handle(cx)
                                .dispatch_action(&SelectDown, window, cx);
                        }
                    });
                }
            })
        });
        // Table actions (notably Escape) run before capture_key_down. Intercept only
        // navigation shortcuts in this window, even after a popup loses focus.
        let window_id = window.window_handle().window_id();
        let view = cx.entity().downgrade();
        let _navigation_keys = cx.intercept_keystrokes(move |event, window, cx| {
            if window.window_handle().window_id() == window_id {
                let _ = view.update(cx, |this, cx| this.on_navigation_key(&event.keystroke, window, cx));
            }
        });
        let search_input = cx.new(|cx| InputState::new(window, cx).placeholder("全表搜索 · Ctrl+F"));
        let _search_sub = cx.subscribe_in(&search_input, window, |this, _, event: &InputEvent, _, cx| {
            if matches!(event, InputEvent::Change) {
                this.schedule_search(cx);
            }
        });
        let tolerance_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("精确 (如 0.000001)"));
        if prefs.numeric_tolerance > 0.0 {
            let text = format!("{:?}", prefs.numeric_tolerance);
            tolerance_input.update(cx, |input, cx| input.set_value(text, window, cx));
        }
        let _tolerance_sub = cx.subscribe_in(
            &tolerance_input,
            window,
            |this, _, event: &InputEvent, _, cx| {
                if matches!(event, InputEvent::Change | InputEvent::PressEnter { .. }) {
                    this.on_tolerance_input_changed(cx);
                }
            },
        );
        // Each side restores independently. The live list stays empty until a scan succeeds.
        for (i, dir) in prefs.directories.iter().enumerate() {
            let Some(dir) = dir.clone() else { continue };
            cx.spawn_in(window, async move |view, cx| {
                let path = dir.clone();
                let files = cx.background_executor().spawn(async move { list_sas_files(&path) }).await;
                let _ = view.update_in(cx, |this, window, cx| {
                    if this.sides[i].dir.is_some() || this.prefs.directories[i].as_ref() != Some(&dir) {
                        return; // A manual choice (including the same directory) takes precedence.
                    }
                    match files {
                        Ok(files) => this.sides[i].set_folder(Some(dir), files, window, cx),
                        Err(_) => {
                            this.set_folder(i, None, Vec::new(), window, cx);
                            if this.grids.is_none() && !this.comparison.running() {
                                this.status = "上次的文件夹不可用，请重新选择文件夹".into();
                            }
                        }
                    }
                    cx.notify();
                });
            }).detach();
        }
        let _watch_task = Self::spawn_watcher(window, cx);
        cx.spawn_in(window, async move |view, cx| {
            cx.background_executor().timer(Duration::from_millis(1200)).await;
            let _ = view.update_in(cx, |this, window, cx| this.check_update(window, cx));
        })
        .detach();
        let active_pane = match prefs.view_mode {
            DiffViewMode::Unified => GridPane::Unified,
            DiffViewMode::Split => GridPane::SplitLeft,
        };
        Self {
            prefs,
            settings,
            sides,
            batch: BatchState::default(),
            export: ExportState::Idle,
            _file_events: file_events,
            _file_focus_events: file_focus_events,
            _theme_subscription,
            _watch_task,
            grids: None,
            active_pane,
            split_scroll_v: px(0.),
            split_scroll_h: px(0.),
            selected_cell: None,
            cell_menu: None,
            column_chooser: None,
            column_chooser_sub: None,
            copy_feedback: None,
            copy_feedback_gen: 0,
            filter_popup: None,
            filter_sub: None,
            search_input,
            _search_sub,
            _navigation_keys,
            search_gen: Arc::default(),
            searching: false,
            pending_search: None,
            tolerance_input,
            _tolerance_sub,
            tolerance_error: None,
            choosing_folder: false,
            comparison: CompareState::default(),
            compared_paths: (None, None),
            watched_stamps: (None, None),
            status: "选择任意一侧 SAS 文件即可自动比较".into(),
            update: UpdateState::default(),
        }
    }

    fn set_appearance(&mut self, target: Appearance, cx: &mut Context<Self>) {
        if self.prefs.appearance != target {
            self.prefs.appearance = target;
            UiTheme::set_appearance(cx, target);
            fix_table_selection_overlay(cx);
            self.settings.schedule(&self.prefs, cx);
            cx.notify();
        }
    }

    fn on_tolerance_input_changed(&mut self, cx: &mut Context<Self>) {
        let raw = self.tolerance_input.read(cx).value().to_string();
        match parse_numeric_tolerance(&raw) {
            Ok(tolerance) => {
                self.tolerance_error = None;
                if self.prefs.numeric_tolerance.to_bits() != tolerance.to_bits() {
                    self.prefs.numeric_tolerance = tolerance;
                    self.settings.schedule(&self.prefs, cx);
                    if let Some(grids) = &self.grids {
                        grids.core.borrow_mut().set_tolerance(tolerance);
                        self.refresh_after_rebuild(cx);
                    }
                }
            }
            Err(message) => {
                self.tolerance_error = Some(message);
            }
        }
        cx.notify();
    }

    fn reset_tolerance(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.tolerance_input
            .update(cx, |input, cx| input.set_value("", window, cx));
        self.tolerance_error = None;
        if self.prefs.numeric_tolerance != 0.0 {
            self.prefs.numeric_tolerance = 0.0;
            self.settings.schedule(&self.prefs, cx);
            if let Some(grids) = &self.grids {
                grids.core.borrow_mut().set_tolerance(0.0);
                self.refresh_after_rebuild(cx);
            }
        }
        cx.notify();
    }

    fn check_update(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.update.busy() {
            return;
        }
        self.update.phase = UpdatePhase::Checking;
        self.update.dismissed = false;
        cx.notify();
        cx.spawn_in(window, async move |view, cx| {
            let background = cx.background_executor().clone();
            let result = background.spawn(async { fetch_latest_release() }).await;
            let _ = view.update_in(cx, |this, window, cx| {
                match result {
                    Ok(release) => {
                        if is_newer_version(&release.version, CURRENT_VERSION) {
                            this.update.phase = UpdatePhase::Available;
                            this.update.release = Some(release);
                            this.update.dismissed = false;
                        } else {
                            this.update.phase = UpdatePhase::UpToDate;
                            this.update.release = None;
                            cx.spawn_in(window, async move |view, cx| {
                                cx.background_executor().timer(Duration::from_secs(4)).await;
                                let _ = view.update_in(cx, |this, _window, cx| {
                                    if matches!(this.update.phase, UpdatePhase::UpToDate) {
                                        this.update.phase = UpdatePhase::Idle;
                                        cx.notify();
                                    }
                                });
                            })
                            .detach();
                        }
                    }
                    Err(error) => {
                        this.update.phase = UpdatePhase::Failed(error);
                        this.update.release = None;
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn start_update(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.update.busy() {
            return;
        }
        let Some(release) = self.update.release.clone() else {
            self.check_update(window, cx);
            return;
        };
        let Some(asset) = release.asset.clone() else {
            open_in_browser(&release.html_url);
            return;
        };
        self.update.phase = UpdatePhase::Downloading;
        self.update.downloaded = 0;
        self.update.total = asset.size;
        self.update.dismissed = false;
        cx.notify();

        let progress = Arc::new(AtomicU64::new(0));
        let progress_for_poll = progress.clone();
        cx.spawn_in(window, async move |view, cx| {
            loop {
                cx.background_executor().timer(Duration::from_millis(120)).await;
                let downloaded = progress_for_poll.load(Ordering::Relaxed);
                let keep_going = view
                    .update_in(cx, |this, _window, cx| {
                        if matches!(this.update.phase, UpdatePhase::Downloading) {
                            this.update.downloaded = downloaded;
                            cx.notify();
                            true
                        } else {
                            false
                        }
                    })
                    .unwrap_or(false);
                if !keep_going {
                    break;
                }
            }
        })
        .detach();

        cx.spawn_in(window, async move |view, cx| {
            let background = cx.background_executor().clone();
            let asset_for_task = asset.clone();
            let staged = background
                .spawn(async move {
                    let downloaded = download_asset(&asset_for_task, &progress)?;
                    let expected_name = std::env::current_exe()
                        .ok()
                        .and_then(|path| path.file_name().map(|name| name.to_string_lossy().into_owned()))
                        .unwrap_or_else(|| "sas-data-diff.exe".to_owned());
                    stage_executable(&downloaded, &expected_name)
                })
                .await;
            let staged = match staged {
                Ok(staged) => staged,
                Err(error) => {
                    let _ = view.update_in(cx, |this, _window, cx| {
                        this.update.phase = UpdatePhase::Failed(error);
                        cx.notify();
                    });
                    return;
                }
            };
            if view
                .update_in(cx, |this, _window, cx| {
                    this.update.phase = UpdatePhase::Installing;
                    this.update.downloaded = this.update.total;
                    cx.notify();
                })
                .is_err()
            {
                return;
            }
            let install_result = background.spawn(async move { install_update(&staged) }).await;
            match install_result {
                Ok(()) => {
                    let _ = view.update_in(cx, |_this, _window, cx| {
                        cx.quit();
                    });
                }
                Err(error) => {
                    let _ = view.update_in(cx, |this, _window, cx| {
                        this.update.phase = UpdatePhase::Failed(error);
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    fn retry_update(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.update.release.is_some() {
            if matches!(self.update.phase, UpdatePhase::Failed(_)) {
                self.update.phase = UpdatePhase::Available;
            }
            self.start_update(window, cx);
        } else {
            self.check_update(window, cx);
        }
    }

    fn dismiss_update(&mut self, cx: &mut Context<Self>) {
        self.update.dismissed = true;
        if matches!(self.update.phase, UpdatePhase::Failed(_)) {
            self.update.phase = UpdatePhase::Idle;
        }
        cx.notify();
    }

    fn clear_grid(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.grids = None;
        self.comparison.pending_keys = None;
        self.copy_feedback = None;
        self.search_gen.fetch_add(1, Ordering::Relaxed);
        self.searching = false;
        self.pending_search = None;
        if !self.search_input.read(cx).value().is_empty() {
            self.search_input.update(cx, |input, cx| input.set_value("", window, cx));
        }
        self.split_scroll_v = px(0.);
        self.split_scroll_h = px(0.);
        self.selected_cell = None;
        self.cell_menu = None;
        if !matches!(self.column_chooser.as_ref().map(|p| &p.mode), Some(ChooserMode::Batch { .. })) {
            self.column_chooser = None;
            self.column_chooser_sub = None;
        }
        self.filter_popup = None;
        self.filter_sub = None;
    }

    fn set_view_mode(&mut self, mode: DiffViewMode, window: &mut Window, cx: &mut Context<Self>) {
        if self.prefs.view_mode == mode {
            return;
        }
        let saved_scroll = self.grids.as_ref().map(|grids| {
            let source = grids.active_table(self.prefs.view_mode, self.active_pane);
            let v = source.read(cx).vertical_scroll_handle.0.borrow().base_handle.offset().y;
            let h = source.read(cx).horizontal_scroll_handle.offset().x;
            (v, h)
        });
        self.prefs.view_mode = mode;
        self.settings.schedule(&self.prefs, cx);
        self.active_pane = match mode {
            DiffViewMode::Unified => GridPane::Unified,
            DiffViewMode::Split => self.grids.as_ref()
                .map_or(GridPane::SplitLeft, |g| g.core.borrow().split_pane_for_focus()),
        };
        self.cell_menu = None;
        if let Some(grids) = &self.grids {
            if let Some((v, h)) = saved_scroll {
                self.split_scroll_v = v;
                self.split_scroll_h = h;
                match mode {
                    DiffViewMode::Unified => {
                        grids.unified.update(cx, |table, _| {
                            let vb = table.vertical_scroll_handle.0.borrow().base_handle.clone();
                            let vx = vb.offset().x;
                            vb.set_offset(point(vx, v));
                            let hy = table.horizontal_scroll_handle.offset().y;
                            table.horizontal_scroll_handle.set_offset(point(h, hy));
                        });
                    }
                    DiffViewMode::Split => {
                        for table_entity in [&grids.split_left, &grids.split_right] {
                            table_entity.update(cx, |table, _| {
                                let vb = table.vertical_scroll_handle.0.borrow().base_handle.clone();
                                let vx = vb.offset().x;
                                vb.set_offset(point(vx, v));
                                let hy = table.horizontal_scroll_handle.offset().y;
                                table.horizontal_scroll_handle.set_offset(point(h, hy));
                            });
                        }
                    }
                }
            }
            grids.refresh_all(cx);
            // The two layouts use different column widths and viewport sizes.
            let focus = grids.core.borrow().selection.focus;
            if let Some((row, col)) = focus && grids.core.borrow().selection.is_selected(row, col) {
                grids.reveal(mode, self.active_pane, row, col, cx);
            } else {
                grids.sync_focus_for(mode, self.active_pane, cx);
            }
            window.focus(&grids.active_table(mode, self.active_pane).focus_handle(cx), cx);
        }
        cx.notify();
    }

    fn sync_split_scroll(&mut self, cx: &mut Context<Self>) {
        if self.prefs.view_mode != DiffViewMode::Split {
            return;
        }
        let Some(grids) = &self.grids else { return };
        let (left_v, left_h, right_v, right_h) = {
            let l = grids.split_left.read(cx);
            let r = grids.split_right.read(cx);
            (
                l.vertical_scroll_handle.0.borrow().base_handle.offset().y,
                l.horizontal_scroll_handle.offset().x,
                r.vertical_scroll_handle.0.borrow().base_handle.offset().y,
                r.horizontal_scroll_handle.offset().x,
            )
        };
        if left_v != self.split_scroll_v && right_v == self.split_scroll_v {
            grids.split_right.update(cx, |table, cx| {
                let vb = table.vertical_scroll_handle.0.borrow().base_handle.clone();
                let x = vb.offset().x;
                vb.set_offset(point(x, left_v));
                cx.notify();
            });
            self.split_scroll_v = left_v;
        } else if right_v != self.split_scroll_v && left_v == self.split_scroll_v {
            grids.split_left.update(cx, |table, cx| {
                let vb = table.vertical_scroll_handle.0.borrow().base_handle.clone();
                let x = vb.offset().x;
                vb.set_offset(point(x, right_v));
                cx.notify();
            });
            self.split_scroll_v = right_v;
        } else if left_v != right_v {
            grids.split_right.update(cx, |table, cx| {
                let vb = table.vertical_scroll_handle.0.borrow().base_handle.clone();
                let x = vb.offset().x;
                vb.set_offset(point(x, left_v));
                cx.notify();
            });
            self.split_scroll_v = left_v;
        } else {
            self.split_scroll_v = left_v;
        }

        if left_h != self.split_scroll_h && right_h == self.split_scroll_h {
            grids.split_right.update(cx, |table, cx| {
                let y = table.horizontal_scroll_handle.offset().y;
                table.horizontal_scroll_handle.set_offset(point(left_h, y));
                cx.notify();
            });
            self.split_scroll_h = left_h;
        } else if right_h != self.split_scroll_h && left_h == self.split_scroll_h {
            grids.split_left.update(cx, |table, cx| {
                let y = table.horizontal_scroll_handle.offset().y;
                table.horizontal_scroll_handle.set_offset(point(right_h, y));
                cx.notify();
            });
            self.split_scroll_h = right_h;
        } else if left_h != right_h {
            grids.split_right.update(cx, |table, cx| {
                let y = table.horizontal_scroll_handle.offset().y;
                table.horizontal_scroll_handle.set_offset(point(left_h, y));
                cx.notify();
            });
            self.split_scroll_h = left_h;
        } else {
            self.split_scroll_h = left_h;
        }
    }

    fn toggle_column_chooser(
        &mut self,
        mode: ChooserMode,
        anchor: Point<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.column_chooser.is_some() {
            self.close_column_chooser(cx);
            return;
        }
        if self.filter_popup.is_some() {
            self.close_filter_popup(cx);
        }
        self.cell_menu = None;
        if self.grids.is_none() && !matches!(mode, ChooserMode::Batch { .. }) {
            return;
        }
        let placeholder = match &mode {
            ChooserMode::Visibility => "搜索列名…",
            ChooserMode::Keys(_) => "搜索左右共同列…",
            ChooserMode::Metadata { .. } => "搜索变量、属性或值…",
            ChooserMode::Batch { .. } => "搜索文件名、状态或提示…",
        };
        let search_input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
        let sub = cx.subscribe_in(&search_input, window, |this, entity, event, _, cx| {
            if matches!(event, InputEvent::Change) {
                if let Some(popup) = &mut this.column_chooser {
                    popup.search = entity.read(cx).value().to_string();
                    popup.page = 0;
                    popup.scroll_handle.set_offset(point(px(0.), px(0.)));
                }
                cx.notify();
            }
        });
        self.column_chooser = Some(ColumnChooserPopup {
            mode,
            page: 0,
            anchor,
            search: String::new(),
            search_input: search_input.clone(),
            scroll_handle: ScrollHandle::new(),
        });
        self.column_chooser_sub = Some(sub);
        search_input.update(cx, |input, cx| input.focus(window, cx));
        cx.notify();
    }

    fn toggle_key(&mut self, upper: Option<&str>, cx: &mut Context<Self>) {
        let Some(ChooserMode::Keys(keys)) = self.column_chooser.as_mut().map(|p| &mut p.mode) else { return };
        match upper {
            None => keys.clear(),
            Some(name) if keys.iter().any(|k| k == name) => keys.retain(|k| k != name),
            Some(name) => keys.push(name.to_owned()),
        }
        cx.notify();
    }

    fn apply_keys(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(ChooserMode::Keys(keys)) = self.column_chooser.as_ref().map(|p| &p.mode) else { return };
        let keys = keys.clone();
        let Some(grids) = &self.grids else { return };
        if keys.iter().any(|name| grids.core.borrow().data.shared_column(name).is_none()) {
            return;
        }
        let changed = self.comparison.keys(&grids.core.borrow().data.keys) != keys;
        self.dismiss_comparison_panel(window, cx);
        if changed {
            self.compare_with_keys(Some(keys), window, cx);
        }
    }

    fn dismiss_comparison_panel(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.close_column_chooser(cx);
        if let Some(grids) = &self.grids {
            window.focus(&grids.active_table(self.prefs.view_mode, self.active_pane).focus_handle(cx), cx);
        }
    }

    fn close_column_chooser(&mut self, cx: &mut Context<Self>) {
        if self.column_chooser.take().is_some() {
            self.column_chooser_sub = None;
            cx.notify();
        }
    }

    fn set_column_hidden(&mut self, upper: &str, hidden: bool, cx: &mut Context<Self>) {
        let Some(grids) = &self.grids else { return };
        let changed = grids.core.borrow_mut().set_column_hidden(upper, hidden);
        if changed {
            self.refresh_after_rebuild(cx);
            cx.notify();
        }
    }

    fn hide_selected_columns(&mut self, cx: &mut Context<Self>) {
        let Some(grids) = &self.grids else { return };
        let hidden_count = grids.core.borrow_mut().hide_selected_columns();
        self.cell_menu = None;
        if hidden_count > 0 {
            self.refresh_after_rebuild(cx);
        }
        cx.notify();
    }

    fn show_all_columns(&mut self, cx: &mut Context<Self>) {
        let Some(grids) = &self.grids else { return };
        let changed = grids.core.borrow_mut().show_all_columns();
        if changed {
            self.refresh_after_rebuild(cx);
            cx.notify();
        }
    }

    fn toggle_all_chooser_columns(&mut self, cx: &mut Context<Self>) {
        let Some(grids) = &self.grids else { return };
        let needle = self
            .column_chooser
            .as_ref()
            .map(|p| p.search.trim().to_lowercase())
            .unwrap_or_default();
        let (matching, all_visible) = {
            let core = grids.core.borrow();
            let matching: Vec<String> = core
                .data
                .columns
                .iter()
                .filter(|col| needle.is_empty() || col.name.to_lowercase().contains(&needle))
                .map(|col| col.name.to_ascii_uppercase())
                .collect();
            let all_visible =
                !matching.is_empty() && matching.iter().all(|u| !core.data.is_upper_hidden(u));
            (matching, all_visible)
        };
        if matching.is_empty() {
            return;
        }
        let changed = grids
            .core
            .borrow_mut()
            .set_columns_hidden_batch(&matching, all_visible);
        if changed {
            self.refresh_after_rebuild(cx);
            cx.notify();
        }
    }

    fn open_cell_menu(&mut self, pane: GridPane, anchor: Point<Pixels>, cx: &mut Context<Self>) {
        if self.filter_popup.is_some() {
            self.close_filter_popup(cx);
        }
        if self.column_chooser.is_some() {
            self.close_column_chooser(cx);
        }
        self.active_pane = pane;
        let Some(grids) = &self.grids else { return };
        let (count, selected_cols, has_left, has_right) = {
            let core = grids.core.borrow();
            let count = core
                .selection
                .selected_count(core.visible_rows.len(), core.visible_cols.len());
            let selected_cols = core.selected_column_count();
            let (has_left, has_right) = core.selection_has_sides();
            (count, selected_cols, has_left, has_right)
        };
        if count == 0 {
            return;
        }
        self.cell_menu = Some(CellContextMenu {
            pane,
            anchor,
            count,
            selected_cols,
            has_left,
            has_right,
        });
        cx.notify();
    }

    fn close_cell_menu(&mut self, cx: &mut Context<Self>) {
        if self.cell_menu.take().is_some() {
            cx.notify();
        }
    }

    fn end_cell_drag(&mut self, _cx: &mut Context<Self>) {
        if let Some(grids) = &self.grids {
            let mut core = grids.core.borrow_mut();
            if core.selection.drag_mode != DragMode::None {
                core.selection.end_drag();
            }
        }
    }

    fn default_copy_mode(&self) -> CopyMode {
        match self.prefs.view_mode {
            DiffViewMode::Unified => CopyMode::Display,
            DiffViewMode::Split => self.active_pane.default_copy_mode(),
        }
    }

    fn copy_selection(
        &mut self,
        mode: CopyMode,
        include_headers: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(grids) = &self.grids else { return };
        let result = grids.core.borrow().copy_selected_text(mode, include_headers);
        let Some((text, count)) = result else { return };
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.cell_menu = None;
        self.copy_feedback_gen += 1;
        let generation = self.copy_feedback_gen;
        self.copy_feedback = Some((generation, format!("已复制 {count} 格")));
        cx.spawn_in(window, async move |view, cx| {
            cx.background_executor().timer(Duration::from_secs(2)).await;
            let _ = view.update(cx, |this, cx| {
                if this.copy_feedback_gen == generation {
                    this.copy_feedback = None;
                    cx.notify();
                }
            });
        })
        .detach();
        cx.notify();
    }

    fn select_all_cells(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(grids) = &self.grids else { return };
        let focus_cell = {
            let mut core = grids.core.borrow_mut();
            let rows = core.visible_rows.len();
            let cols = core.visible_cols.len();
            core.selection.select_all(rows, cols);
            core.selection.focus.and_then(|(vr, vc)| {
                let sr = core.source_row(vr)?;
                let sc = core.source_col(vc)?;
                Some((sr, sc))
            })
        };
        grids.sync_focus_for(self.prefs.view_mode, self.active_pane, cx);
        let focus_handle = grids
            .active_table(self.prefs.view_mode, self.active_pane)
            .focus_handle(cx);
        window.focus(&focus_handle, cx);
        self.selected_cell = focus_cell;
        self.cell_menu = None;
        cx.notify();
    }

    fn clear_cell_selection(&mut self, cx: &mut Context<Self>) {
        if let Some(grids) = &self.grids {
            grids.core.borrow_mut().selection.clear();
            grids.sync_focus_for(self.prefs.view_mode, self.active_pane, cx);
        }
        self.selected_cell = None;
        self.cell_menu = None;
        cx.notify();
    }

    fn schedule_search(&mut self, cx: &mut Context<Self>) {
        let counter = self.search_gen.clone();
        let generation = counter.fetch_add(1, Ordering::Relaxed) + 1;
        let needle = self.search_input.read(cx).value();
        self.pending_search = None;
        self.searching = !needle.trim().is_empty() && self.grids.is_some();
        cx.notify();
        let Some(grids) = &self.grids else { return };
        grids.core.borrow_mut().matches = CellHits::default();
        grids.notify_all(cx);
        if !self.searching { return; }

        let background = cx.background_executor().clone();
        cx.spawn(async move |view, cx| {
            background.timer(Duration::from_millis(180)).await;
            if counter.load(Ordering::Relaxed) != generation { return; }
            let Ok(Some(snapshot)) = view.update(cx, |this, _| {
                this.grids.as_ref().map(|grids| grids.core.borrow().search_snapshot())
            }) else { return };
            let Some(hits) = background.spawn(async move {
                snapshot.search(&needle, || counter.load(Ordering::Relaxed) != generation)
            }).await else { return };
            let pending = view.update(cx, |this, cx| {
                // A filter, refresh or new query can finish before the old worker returns.
                if this.search_gen.load(Ordering::Relaxed) != generation { return None; }
                let grids = this.grids.as_ref()?;
                grids.core.borrow_mut().matches = hits;
                grids.notify_all(cx);
                this.searching = false;
                cx.notify();
                this.pending_search.take()
            });
            if let Ok(Some((back, handle))) = pending {
                let _ = handle.update(cx, |_, window, cx| {
                    let _ = view.update(cx, |this, cx| {
                        if this.search_gen.load(Ordering::Relaxed) == generation {
                            this.jump(Navigation::Search, back, window, cx);
                        }
                    });
                });
            }
        }).detach();
    }

    fn clear_search(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.search_input.update(cx, |input, cx| input.set_value("", window, cx));
        self.schedule_search(cx);
        if let Some(grids) = &self.grids {
            window.focus(&grids.active_table(self.prefs.view_mode, self.active_pane).focus_handle(cx), cx);
        }
    }

    fn toggle_only_diffs(&mut self, cx: &mut Context<Self>) {
        let Some(grids) = &self.grids else { return };
        grids.core.borrow_mut().toggle_only_diffs();
        self.refresh_after_rebuild(cx);
    }

    fn jump(&mut self, target: Navigation, back: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.pending_search = None;
        if target == Navigation::Search && self.searching {
            self.pending_search = Some((back, window.window_handle()));
            return;
        }
        let Some(grids) = &self.grids else { return };
        let (row, col) = {
            let mut core = grids.core.borrow_mut();
            let Some(pane) = core.navigate(target, back, self.active_pane) else { return };
            self.active_pane = pane;
            let Some((row, col)) = core.selection.focus else { return };
            self.selected_cell = core.source_row(row).zip(core.source_col(col));
            (row, col)
        };
        self.cell_menu = None;
        self.copy_feedback = None;
        grids.reveal(self.prefs.view_mode, self.active_pane, row, col, cx);
        if target == Navigation::Difference || !self.search_input.focus_handle(cx).is_focused(window) {
            window.focus(&grids.active_table(self.prefs.view_mode, self.active_pane).focus_handle(cx), cx);
        }
        cx.notify();
    }

    fn extend_selection_by_key(&mut self, key: &str, cx: &mut Context<Self>) -> bool {
        let Some(grids) = &self.grids else {
            return false;
        };
        let moved = {
            let mut core = grids.core.borrow_mut();
            let rows = core.visible_rows.len();
            let cols = core.visible_cols.len();
            if rows == 0 || cols == 0 {
                return false;
            }
            let (r, c) = core
                .selection
                .focus
                .or(core.selection.anchor)
                .unwrap_or((0, 0));
            let r = r.min(rows - 1);
            let c = c.min(cols - 1);
            let page_step = 15usize;
            let (nr, nc) = match key {
                "up" => (r.saturating_sub(1), c),
                "down" => ((r + 1).min(rows - 1), c),
                "left" => (r, c.saturating_sub(1)),
                "right" => (r, (c + 1).min(cols - 1)),
                "home" => (r, 0),
                "end" => (r, cols - 1),
                "pageup" => (r.saturating_sub(page_step), c),
                "pagedown" => ((r + page_step).min(rows - 1), c),
                _ => return false,
            };
            core.selection.extend_focus(nr, nc);
            core.source_row(nr)
                .zip(core.source_col(nc))
                .map(|(sr, sc)| (nr, nc, sr, sc))
        };
        if let Some((nr, nc, sr, sc)) = moved {
            grids.reveal(self.prefs.view_mode, self.active_pane, nr, nc, cx);
            self.selected_cell = Some((sr, sc));
            cx.notify();
            true
        } else {
            false
        }
    }

    fn on_navigation_key(&mut self, stroke: &gpui_kit::Keystroke, window: &mut Window, cx: &mut Context<Self>) {
        if self.choosing_folder || matches!(self.export, ExportState::Choosing) { return; }
        let key = stroke.key.as_str();
        if !matches!(key, "shift" | "control" | "alt" | "platform") {
            self.pending_search = None;
        }
        if key == "escape" && let Some(popup) = &self.column_chooser {
            if !popup.search_input.read(cx).is_composing() {
                if matches!(popup.mode, ChooserMode::Visibility) {
                    self.close_column_chooser(cx);
                } else {
                    self.dismiss_comparison_panel(window, cx);
                }
                cx.stop_propagation();
                window.prevent_default();
            }
            return;
        }
        if self.grids.is_none() || self.cell_menu.is_some() || self.other_input_active(window, cx)
            || stroke.modifiers.alt || self.search_input.read(cx).is_composing()
        {
            return;
        }
        let ctrl = stroke.modifiers.control || stroke.modifiers.platform;
        let shift = stroke.modifiers.shift;
        if ctrl && !shift && key.eq_ignore_ascii_case("f") {
            self.search_input.update(cx, |input, cx| {
                input.focus(window, cx);
                input.select_all(window, cx);
            });
        } else if !ctrl && (key == "f3" || (key == "enter" && self.search_input.focus_handle(cx).is_focused(window))) {
            self.jump(Navigation::Search, shift, window, cx);
        } else if !ctrl && key == "escape" && (self.search_input.focus_handle(cx).is_focused(window)
            || !self.search_input.read(cx).value().is_empty())
        {
            self.clear_search(window, cx);
        } else if !ctrl && key == "f7" {
            self.jump(Navigation::Difference, shift, window, cx);
        } else if ctrl && shift && key.eq_ignore_ascii_case("d") {
            self.toggle_only_diffs(cx);
        } else {
            return;
        }
        cx.stop_propagation();
        window.prevent_default();
    }

    fn other_input_active(&self, window: &Window, cx: &GpuiApp) -> bool {
        self.choosing_folder || self.filter_popup.is_some() || self.column_chooser.is_some()
            || self.tolerance_input.focus_handle(cx).is_focused(window)
            || self.sides.iter().any(|side| side.select.focus_handle(cx).is_focused(window) || side.select.read(cx).is_open())
    }

    fn on_capture_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.choosing_folder || matches!(self.export, ExportState::Choosing) { return; }
        let key = event.keystroke.key.as_str();
        if key == "escape" {
            if self.cell_menu.is_some() {
                self.close_cell_menu(cx);
                cx.stop_propagation();
                return;
            }
            if self.column_chooser.is_some() {
                return;
            }
            if self.filter_popup.is_some() {
                self.close_filter_popup(cx);
                cx.stop_propagation();
                return;
            }
            if self.sides[0].select.focus_handle(cx).is_focused(window)
                || self.sides[1].select.focus_handle(cx).is_focused(window)
            {
                window.blur(cx);
                cx.stop_propagation();
                return;
            }
        }
        if self.other_input_active(window, cx) || self.search_input.focus_handle(cx).is_focused(window) {
            return;
        }
        let ctrl = event.keystroke.modifiers.control || event.keystroke.modifiers.platform;
        let alt = event.keystroke.modifiers.alt;
        let shift = event.keystroke.modifiers.shift;
        let Some((has_sel, focused_pane)) = self.grids.as_ref().map(|grids| {
            let has_sel = {
                let core = grids.core.borrow();
                core.selection
                    .has_selection(core.visible_rows.len(), core.visible_cols.len())
            };
            let focused_pane = grids.focused_pane(self.prefs.view_mode, window, cx);
            (has_sel, focused_pane)
        }) else {
            return;
        };
        if ctrl && !alt && key.eq_ignore_ascii_case("c") {
            if has_sel {
                let mode = focused_pane
                    .map(GridPane::default_copy_mode)
                    .unwrap_or_else(|| self.default_copy_mode());
                self.copy_selection(mode, shift, window, cx);
                cx.stop_propagation();
                window.prevent_default();
            }
            return;
        }
        if let Some(pane) = focused_pane {
            self.active_pane = pane;
            if ctrl && !alt && !shift && key.eq_ignore_ascii_case("a") {
                self.select_all_cells(window, cx);
                cx.stop_propagation();
                window.prevent_default();
            } else if shift && !ctrl && !alt && self.extend_selection_by_key(key, cx) {
                cx.stop_propagation();
                window.prevent_default();
            }
        }
    }

    fn toggle_filter_popup(
        &mut self,
        key: FilterKey,
        anchor: Point<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.cell_menu = None;
        self.column_chooser = None;
        self.column_chooser_sub = None;
        if self.filter_popup.as_ref().is_some_and(|p| p.key == key) {
            self.close_filter_popup(cx);
            return;
        }
        let Some(grids) = &self.grids else { return };
        let (title, options, checked) = {
            let core = grids.core.borrow();
            let title = match &key {
                FilterKey::RowStatus => "行号 / 行状态".to_owned(),
                FilterKey::Column(upper) => core
                    .data
                    .col_index_by_upper
                    .get(upper)
                    .map(|&idx| core.data.columns[idx].name.clone())
                    .unwrap_or_else(|| upper.clone()),
            };
            let options = core.filter_options(&key);
            let checked = match core.filters.get(&key) {
                Some(values) => options
                    .iter()
                    .filter(|opt| values.contains(&opt.key))
                    .map(|opt| opt.key.clone())
                    .collect(),
                None => options.iter().map(|opt| opt.key.clone()).collect(),
            };
            (title, options, checked)
        };
        let search_input = cx.new(|cx| InputState::new(window, cx).placeholder("输入筛选内容…"));
        let sub = cx.subscribe_in(&search_input, window, |this, entity, event, _, cx| {
            match event {
                InputEvent::Change => {
                    if let Some(popup) = &mut this.filter_popup {
                        popup.search = entity.read(cx).value().to_string();
                        popup.scroll_handle.set_offset(point(px(0.), px(0.)));
                    }
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    this.apply_filter_popup(cx);
                }
                _ => {}
            }
        });
        let key_for_grid = key.clone();
        self.filter_popup = Some(FilterPopup {
            key,
            title,
            anchor,
            options,
            checked,
            search: String::new(),
            match_mode: FilterMatchMode::Contains,
            search_input: search_input.clone(),
            scroll_handle: ScrollHandle::new(),
        });
        self.filter_sub = Some(sub);
        grids.core.borrow_mut().open_filter_key = Some(key_for_grid);
        grids.notify_all(cx);
        search_input.update(cx, |input, cx| input.focus(window, cx));
        cx.notify();
    }

    fn close_filter_popup(&mut self, cx: &mut Context<Self>) {
        self.filter_popup = None;
        self.filter_sub = None;
        if let Some(grids) = &self.grids {
            grids.core.borrow_mut().open_filter_key = None;
            grids.notify_all(cx);
        }
        cx.notify();
    }

    fn apply_filter_popup(&mut self, cx: &mut Context<Self>) {
        let Some(mut popup) = self.filter_popup.take() else { return };
        self.filter_sub = None;
        self.cell_menu = None;
        popup.search = popup.search_input.read(cx).value().to_string();
        let had_search = !popup.search.trim().is_empty();
        let selected: HashSet<String> = popup
            .visible_options()
            .into_iter()
            .filter(|opt| popup.checked.contains(&opt.key))
            .map(|opt| opt.key.clone())
            .collect();
        let total = popup.options.len();
        let key = popup.key;
        if let Some(grids) = &self.grids {
            {
                let mut core = grids.core.borrow_mut();
                core.open_filter_key = None;
                core.apply_filter(key, selected, total, had_search);
            }
            self.refresh_after_rebuild(cx);
        }
        cx.notify();
    }

    fn clear_filter_popup(&mut self, cx: &mut Context<Self>) {
        let Some(popup) = self.filter_popup.take() else { return };
        self.filter_sub = None;
        self.cell_menu = None;
        if let Some(grids) = &self.grids {
            {
                let mut core = grids.core.borrow_mut();
                core.open_filter_key = None;
                core.clear_filter(&popup.key);
            }
            self.refresh_after_rebuild(cx);
        }
        cx.notify();
    }

    fn clear_all_filters(&mut self, cx: &mut Context<Self>) {
        self.filter_popup = None;
        self.filter_sub = None;
        self.cell_menu = None;
        if let Some(grids) = &self.grids {
            {
                let mut core = grids.core.borrow_mut();
                core.open_filter_key = None;
                core.clear_all_filters();
            }
            self.refresh_after_rebuild(cx);
        }
        cx.notify();
    }

    fn toggle_filter_value(&mut self, key: &str, cx: &mut Context<Self>) {
        if let Some(popup) = &mut self.filter_popup && !popup.checked.remove(key) {
            popup.checked.insert(key.to_owned());
        }
        cx.notify();
    }

    fn toggle_filter_all(&mut self, cx: &mut Context<Self>) {
        if let Some(popup) = &mut self.filter_popup {
            let visible_keys: Vec<String> = popup
                .visible_options()
                .into_iter()
                .map(|opt| opt.key.clone())
                .collect();
            let all = popup.all_visible_checked() == Some(true);
            for key in visible_keys {
                if all {
                    popup.checked.remove(&key);
                } else {
                    popup.checked.insert(key);
                }
            }
        }
        cx.notify();
    }

    fn sort_filter_options(&mut self, ascending: bool, cx: &mut Context<Self>) {
        if let Some(popup) = &mut self.filter_popup {
            popup.sort_options(ascending);
            popup.scroll_handle.set_offset(point(px(0.), px(0.)));
        }
        cx.notify();
    }

    fn set_filter_mode(&mut self, mode: FilterMatchMode, cx: &mut Context<Self>) {
        if let Some(popup) = &mut self.filter_popup {
            popup.match_mode = mode;
            popup.scroll_handle.set_offset(point(px(0.), px(0.)));
        }
        cx.notify();
    }

    fn refresh_after_rebuild(&mut self, cx: &mut Context<Self>) {
        // View indices and cached filter options belong to the previous alignment.
        self.selected_cell = None;
        self.cell_menu = None;
        self.copy_feedback = None;
        if self.filter_popup.is_some() {
            self.close_filter_popup(cx);
        }
        if let Some(grids) = &self.grids {
            for table in [&grids.unified, &grids.split_left, &grids.split_right] {
                table.update(cx, clear_table_focus_only);
            }
            grids.refresh_all(cx);
        }
        self.schedule_search(cx);
    }

    fn clear_side(&mut self, side: usize, window: &mut Window, cx: &mut Context<Self>) {
        if self.sides[side].selected(cx).is_some() {
            self.sides[side].select.update(cx, |select, cx| select.set_value(None, window, cx));
            self.start_compare(window, cx);
        } else {
            self.set_folder(side, None, Vec::new(), window, cx);
            cx.notify();
        }
    }

    fn set_folder(&mut self, side: usize, dir: Option<PathBuf>, files: Vec<PathBuf>, window: &mut Window, cx: &mut Context<Self>) {
        if self.sides[side].dir != dir {
            self.batch = BatchState::default();
        }
        if self.prefs.directories[side] != dir {
            self.prefs.directories[side].clone_from(&dir);
            self.settings.schedule(&self.prefs, cx);
        }
        self.sides[side].set_folder(dir, files, window, cx);
    }

    fn choose_folder(&mut self, side: usize, window: &mut Window, cx: &mut Context<Self>) {
        if self.choosing_folder || matches!(self.export, ExportState::Choosing) { return; }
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
                        this.set_folder(side, Some(dir), files, window, cx);
                        if this.sides.iter().any(|s| s.selected(cx).is_some()) {
                            this.start_compare(window, cx);
                        } else {
                            this.compared_paths = (None, None);
                            this.watched_stamps = (None, None);
                            this.clear_grid(window, cx);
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

    fn can_export(&self, batch: bool) -> bool {
        if self.export.busy() || self.choosing_folder { return false; }
        if batch {
            self.batch.complete()
        } else {
            self.grids.is_some() && !self.comparison.running() && self.tolerance_error.is_none()
        }
    }

    fn export_excel(&mut self, batch: bool, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_export(batch) { return; }
        let (report, suggested) = if batch {
            let Some(report) = ExcelReport::batch(&self.batch) else { return };
            (report, "SAS-批量比较.xlsx")
        } else {
            let Some(grids) = &self.grids else { return };
            let paths = [self.compared_paths.0.clone(), self.compared_paths.1.clone()];
            (ExcelReport::current(&grids.core.borrow(), paths), "SAS-当前视图.xlsx")
        };
        let dir = self.sides.iter().find_map(|side| side.dir.as_deref()).unwrap_or(Path::new(""));
        self.pending_search = None;
        self.export = ExportState::Choosing;
        cx.notify();
        let receiver = cx.prompt_for_new_path(dir, Some(suggested));
        cx.spawn_in(window, async move |view, cx| {
            let state = match receiver.await {
                Ok(Ok(Some(path))) => {
                    if view.update_in(cx, |this, _, cx| {
                        this.export = ExportState::Writing;
                        cx.notify();
                    }).is_err() { return; }
                    let result = cx.background_executor().spawn(async move { report.save(&path) }).await;
                    match result {
                        Ok(path) => ExportState::Saved(path),
                        Err(e) => ExportState::Failed(e.to_string()),
                    }
                }
                Ok(Ok(None)) => ExportState::Idle,
                Ok(Err(e)) => ExportState::Failed(format!("无法选择保存位置：{e}")),
                Err(_) => ExportState::Failed("保存对话框未返回结果".into()),
            };
            let _ = view.update_in(cx, |this, _, cx| {
                this.export = state;
                cx.notify();
            });
        }).detach();
    }

    fn export_feedback(&self, theme: &UiTheme, cx: &Context<Self>) -> Option<AnyElement> {
        let colors = &theme.colors;
        let (message, color) = match &self.export {
            ExportState::Idle => return None,
            ExportState::Choosing => ("请选择 Excel 保存位置…".into(), colors.info),
            ExportState::Writing => ("正在后台导出 Excel…".into(), colors.info),
            ExportState::Saved(path) => (format!("Excel 已保存：{}", path.display()), colors.info),
            ExportState::Failed(e) => (format!("Excel 导出失败：{e}"), colors.destructive),
        };
        Some(div().flex().items_center().text_xs().gap(px(4.))
            .child(div().id("export-message").flex_1().min_w_0().max_h(px(38.)).overflow_y_scroll().text_color(color).child(message))
            .when(matches!(self.export, ExportState::Saved(_)), |el| el.child(
                Button::new("reveal-report").size(ButtonSize::Xs).variant(ButtonVariant::Outline).label("定位文件")
                    .on_click(cx.listener(|this, _, _, cx| {
                        if let ExportState::Saved(path) = &this.export { cx.reveal_path(path); }
                    }))))
            .when(!self.export.busy(), |el| el.child(
                Button::new("dismiss-export").size(ButtonSize::Xs).variant(ButtonVariant::Ghost).label("关闭")
                    .on_click(cx.listener(|this, _, _, cx| { this.export = ExportState::Idle; cx.notify(); }))))
            .into_any_element())
    }

    fn batch_keys(&self) -> Vec<String> {
        self.grids.as_ref().map(|g| self.comparison.keys(&g.core.borrow().data.keys).to_vec()).unwrap_or_default()
    }

    fn start_batch(&mut self, use_keys: bool, window: &mut Window, cx: &mut Context<Self>) {
        let [Some(left), Some(right)] = self.sides.each_ref().map(|s| s.dir.clone()) else { return };
        if self.batch.task.is_some() || self.comparison.running() || self.tolerance_error.is_some() { return; }
        let options = BatchOptions {
            tolerance: self.prefs.numeric_tolerance,
            keys: if use_keys { self.batch_keys() } else { Vec::new() },
        };
        if let Some(popup) = &mut self.column_chooser {
            popup.page = 0;
            popup.scroll_handle.set_offset(point(px(0.), px(0.)));
        }
        self.batch = BatchState {
            options: options.clone(), message: "正在扫描两个文件夹…".into(), ..Default::default()
        };
        let background = cx.background_executor().clone();
        self.batch.task = Some(cx.spawn_in(window, async move |view, cx| {
            let scan = background.spawn(async move {
                let files = [list_sas_files(&left)?, list_sas_files(&right)?];
                Ok::<_, String>(pair_sas_files(files))
            }).await;
            let total = scan.as_ref().map_or(0, Vec::len);
            if let Ok(pairs) = scan.as_ref() {
                for pair in pairs {
                    let name = pair.name();
                    if view.update_in(cx, |this, _, cx| {
                        this.batch.total = total;
                        this.batch.message = format!("正在比较：{name}");
                        cx.notify();
                    }).is_err() { return; }
                    // Keep only one pair of source datasets in memory at a time.
                    let pair = BatchPair { paths: pair.paths.clone(), ambiguous: pair.ambiguous };
                    let config = options.clone();
                    let result = background.spawn(async move { BatchResult::run(pair, &config) }).await;
                    if view.update_in(cx, |this, _, cx| {
                        this.batch.results.push(Arc::new(result));
                        cx.notify();
                    }).is_err() { return; }
                }
            }
            let _ = view.update_in(cx, |this, _, cx| {
                this.batch.task = None;
                this.batch.message = match scan {
                    Err(e) => e,
                    Ok(_) if total == 0 => "两侧均未找到 SAS7BDAT 文件".into(),
                    Ok(_) => "比较完成 · 点击查看可打开当前磁盘文件".into(),
                };
                cx.notify();
            });
        }));
        cx.notify();
    }

    fn open_batch_result(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(row) = self.batch.results.get(index) else { return };
        if row.outcome.is_err() || self.batch.options.tolerance != self.prefs.numeric_tolerance || self.tolerance_error.is_some() { return; }
        let mut indices = [None, None];
        for (i, path) in row.pair.paths.iter().enumerate() {
            if let Some(path) = path {
                let Some(index) = self.sides[i].files.iter().position(|p| p == path) else {
                    self.batch.message = "列表已变化，请重新选择文件夹或重新比较".into();
                    cx.notify();
                    return;
                };
                indices[i] = Some(index.to_string());
            }
        }
        let keys = if indices.contains(&None) { Vec::new() } else { self.batch.options.keys.clone() };
        self.close_column_chooser(cx);
        window.blur(cx);
        for (side, index) in self.sides.iter().zip(indices) {
            side.select.update(cx, |s, cx| s.set_value(index.map(Into::into), window, cx));
        }
        // Opening a batch item starts with all columns/rows, even for the previously selected pair.
        self.clear_grid(window, cx);
        self.compare_with_keys(Some(keys), window, cx);
    }

    fn start_compare(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.compare_with_keys(None, window, cx);
    }

    fn compare_with_keys(&mut self, keys: Option<Vec<String>>, window: &mut Window, cx: &mut Context<Self>) {
        let left = self.sides[0].selected(cx).cloned();
        let right = self.sides[1].selected(cx).cloned();

        if left.is_none() && right.is_none() {
            self.clear_grid(window, cx);
            self.compared_paths = (None, None);
            self.watched_stamps = (None, None);
            self.status = "选择任意一侧 SAS 文件即可自动比较".into();
            cx.notify();
            return;
        }

        let same_paths = self.compared_paths == (left.clone(), right.clone());
        if !same_paths {
            self.clear_grid(window, cx);
            self.compared_paths = (left.clone(), right.clone());
        }
        let options = self.grids.as_ref().map(|g| g.core.borrow().view_options()).unwrap_or_default();
        let generation = self.comparison.begin(keys, &options.keys);
        let requested_keys = self.comparison.keys(&options.keys).to_vec();
        let mut cached = if self.comparison.reading_files {
            None
        } else {
            self.grids.as_ref().map(|g| (self.watched_stamps, g.core.borrow().data.clone()))
        };
        self.status = "正在读取并比较数据…".into();
        cx.notify();

        let tolerance = self.prefs.numeric_tolerance;
        let background = cx.background_executor().clone();
        cx.spawn_in(window, async move |view, cx| {
            let mut attempt = 0;
            let (stamps, result) = loop {
                attempt += 1;
                let left_path = left.clone();
                let right_path = right.clone();
                let mut options = options.clone();
                options.keys.clone_from(&requested_keys);
                let reuse = cached.take();
                let (stamps, result) = background.spawn(async move {
                    if let Some((stamps, mut data)) = reuse {
                        data.configure(options.hidden, options.keys);
                        return (stamps, Ok(GridCore::new(data, options.filters, options.only_diffs)));
                    }
                    let stamps = (
                        left_path.as_deref().and_then(file_stamp),
                        right_path.as_deref().and_then(file_stamp),
                    );
                    let result = compare_files(left_path.as_deref(), right_path.as_deref(), tolerance, options);
                    (stamps, result)
                }).await;
                if result.is_ok() || attempt >= 3 {
                    break (stamps, result);
                }
                background.timer(Duration::from_millis(450)).await;
            };
            let _ = view.update_in(cx, |this, window, cx| {
                if !this.comparison.finish(generation) {
                    return;
                }
                this.watched_stamps = stamps;
                match result {
                    Ok(mut prepared) => {
                        if prepared.data.numeric_tolerance.to_bits() != this.prefs.numeric_tolerance.to_bits() {
                            prepared.set_tolerance(this.prefs.numeric_tolerance);
                        }
                        if same_paths && let Some(grids) = &this.grids {
                            grids.core.borrow_mut().install_refresh(prepared, &options);
                            this.refresh_after_rebuild(cx);
                        } else {
                            let app_handle = cx.entity().downgrade();
                            let on_open_filter: FilterOpenHandler = Rc::new(move |key, pos, window, cx| {
                                let _ = app_handle.update(cx, |this, cx| {
                                    this.toggle_filter_popup(key, pos, window, cx);
                                });
                            });
                            let menu_handle = cx.entity().downgrade();
                            let on_open_cell_menu: CellMenuOpenHandler = Rc::new(move |pane, pos, _, cx| {
                                let _ = menu_handle.update(cx, |this, cx| {
                                    this.open_cell_menu(pane, pos, cx);
                                });
                            });
                            let hide_handle = cx.entity().downgrade();
                            let on_hide_column: HideColumnHandler = Rc::new(move |upper, _, cx| {
                                let _ = hide_handle.update(cx, |this, cx| {
                                    this.set_column_hidden(&upper, true, cx);
                                });
                            });
                            let core = Rc::new(RefCell::new(prepared));
                            let make_table = |pane: GridPane, window: &mut Window, cx: &mut Context<Self>| {
                                let core = core.clone();
                                let on_open_filter = on_open_filter.clone();
                                let on_open_cell_menu = on_open_cell_menu.clone();
                                let on_hide_column = on_hide_column.clone();
                                cx.new(|cx| {
                                    TableState::new(
                                        Grid::new(
                                            core,
                                            pane,
                                            on_open_filter,
                                            on_open_cell_menu,
                                            on_hide_column,
                                        ),
                                        window,
                                        cx,
                                    )
                                    .cell_selectable(true)
                                    .row_header(false)
                                    .row_selectable(false)
                                    .loop_selection(false)
                                })
                            };
                            let unified = make_table(GridPane::Unified, window, cx);
                            let split_left = make_table(GridPane::SplitLeft, window, cx);
                            let split_right = make_table(GridPane::SplitRight, window, cx);
                            let subscribe_pane = |pane: GridPane,
                                                  entity: &Entity<TableState<Grid>>,
                                                  peer: Option<Entity<TableState<Grid>>>,
                                                  window: &mut Window,
                                                  cx: &mut Context<Self>| {
                                let table_for_events = entity.clone();
                                cx.subscribe_in(entity, window, move |this, _, event, _, cx| {
                                    match *event {
                                        TableEvent::SelectCell(view_row, col) if col > 0 => {
                                            let detail_cell = table_for_events.update(cx, |table, _| {
                                                table.delegate_mut().on_table_select_cell(view_row, col - 1);
                                                let core = table.delegate().core.borrow();
                                                let sr = core.source_row(view_row)?;
                                                let sc = core.source_col(col - 1)?;
                                                Some((sr, sc))
                                            });
                                            if let Some(peer) = &peer {
                                                peer.update(cx, clear_table_focus_only);
                                            }
                                            this.active_pane = pane;
                                            this.selected_cell = detail_cell;
                                            this.cell_menu = None;
                                            cx.notify();
                                        }
                                        TableEvent::SelectColumn(col) if col > 0 => {
                                            let focus_cell = table_for_events.update(cx, |table, cx| {
                                                let focus = {
                                                    let mut core = table.delegate().core.borrow_mut();
                                                    let rows = core.visible_rows.len();
                                                    core.selection.select_column(col - 1, rows, false, false);
                                                    core.selection.focus.and_then(|(vr, vc)| {
                                                        let sr = core.source_row(vr)?;
                                                        let sc = core.source_col(vc)?;
                                                        Some((sr, sc))
                                                    })
                                                };
                                                sync_table_focus_from_selection(table, cx);
                                                focus
                                            });
                                            if let Some(peer) = &peer {
                                                peer.update(cx, clear_table_focus_only);
                                            }
                                            this.active_pane = pane;
                                            this.selected_cell = focus_cell;
                                            this.cell_menu = None;
                                            cx.notify();
                                        }
                                        TableEvent::ClearSelection => {
                                            let (was_synced, detail_cell) =
                                                table_for_events.update(cx, |table, _| {
                                                    let was_synced = table.delegate_mut().on_table_clear_selection();
                                                    let core = table.delegate().core.borrow();
                                                    let rows = core.visible_rows.len();
                                                    let cols = core.visible_cols.len();
                                                    let cell = core
                                                        .selection
                                                        .focus
                                                        .filter(|&(vr, vc)| {
                                                            vr < rows
                                                                && vc < cols
                                                                && core.selection.is_selected(vr, vc)
                                                        })
                                                        .and_then(|(vr, vc)| {
                                                            let sr = core.source_row(vr)?;
                                                            let sc = core.source_col(vc)?;
                                                            Some((sr, sc))
                                                        });
                                                    (was_synced, cell)
                                                });
                                            if !was_synced && let Some(peer) = &peer {
                                                peer.update(cx, clear_table_focus_only);
                                            }
                                            this.selected_cell = detail_cell;
                                            this.cell_menu = None;
                                            cx.notify();
                                        }
                                        _ => {}
                                    }
                                })
                            };
                            let sub_unified = subscribe_pane(GridPane::Unified, &unified, None, window, cx);
                            let sub_left = subscribe_pane(
                                GridPane::SplitLeft,
                                &split_left,
                                Some(split_right.clone()),
                                window,
                                cx,
                            );
                            let sub_right = subscribe_pane(
                                GridPane::SplitRight,
                                &split_right,
                                Some(split_left.clone()),
                                window,
                                cx,
                            );
                            this.selected_cell = None;
                            this.cell_menu = None;
                            if !matches!(this.column_chooser.as_ref().map(|p| &p.mode), Some(ChooserMode::Batch { .. })) {
                                this.column_chooser = None;
                                this.column_chooser_sub = None;
                            }
                            this.filter_popup = None;
                            this.filter_sub = None;
                            this.split_scroll_v = px(0.);
                            this.split_scroll_h = px(0.);
                            this.active_pane = match this.prefs.view_mode {
                                DiffViewMode::Unified => GridPane::Unified,
                                DiffViewMode::Split => GridPane::SplitLeft,
                            };
                            if window.focused(cx).is_none() {
                                let table = if this.prefs.view_mode == DiffViewMode::Split { &split_left } else { &unified };
                                window.focus(&table.focus_handle(cx), cx);
                            }
                            this.grids = Some(GridViews {
                                core,
                                unified,
                                split_left,
                                split_right,
                                _subs: [sub_unified, sub_left, sub_right],
                            });
                        }
                    }
                    Err(error) => {
                        this.clear_grid(window, cx);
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
                        this.comparison.running(),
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
                        if this.sides[i].dir != dirs[i]
                            || this.sides[i].select.read(cx).is_open()
                            || this.sides[i].select.focus_handle(cx).is_focused(window)
                        {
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
                        && !this.comparison.running()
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
        metadata: Some(source.metadata().clone()),
        variables: source.columns().to_vec(),
        names: source.columns().iter().map(|column| column.name().to_owned()).collect(),
        formats: source
            .columns()
            .iter()
            .map(|column| {
                if column.logical_type.is_numeric() {
                    SasFormat::from_parts(
                        column.format.as_deref(),
                        column.format_width,
                        column.format_digits,
                    )
                } else {
                    None
                }
            })
            .collect(),
        columns: source.columns().iter().map(|_| Vec::new()).collect(),
        rows: 0,
    };
    // The batch API retains the NaN payload for special missing values, unlike the row API.
    source.scan().with_decode_mode(DecodeMode::TypedLossless).visit_batches(|batch| {
        for ((target, column), meta) in data.columns.iter_mut().zip(batch.columns).zip(source.columns()) {
            match column {
                ColumnBuffer::F64(buffer) => target.extend(buffer.values.iter().copied().map(Cell::number)),
                ColumnBuffer::RawBytes(buffer) => {
                    target.reserve(batch.row_count);
                    let text_encoding = if meta.logical_type == LogicalType::String { encoding } else { None };
                    for offsets in buffer.offsets.windows(2) {
                        let bytes = &buffer.data[offsets[0] as usize..offsets[1] as usize];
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

fn compare_files(
    left: Option<&Path>,
    right: Option<&Path>,
    tolerance: f64,
    options: ViewOptions,
) -> Result<GridCore, String> {
    let left = match left {
        Some(path) => load_dataset(path).map_err(|error| format!("左侧：{error}"))?,
        None => Dataset::default(),
    };
    let right = match right {
        Some(path) => load_dataset(path).map_err(|error| format!("右侧：{error}"))?,
        None => Dataset::default(),
    };
    let data = DiffData::build_configured(left, right, tolerance, options.hidden, options.keys);
    Ok(GridCore::new(data, options.filters, options.only_diffs))
}

impl App {
    fn navigation_bar(&self, core: &GridCore, colors: &gpuicn::UiColors, cx: &mut Context<Self>) -> Div {
        let focus = core.focus_position();
        let diff_count = core.differences.len;
        let search_count = core.matches.len;
        let has_query = !self.search_input.read(cx).value().is_empty();
        let jump_button = |id: &'static str, label: &'static str, target, back, disabled| {
            Button::new(id)
                .variant(ButtonVariant::Ghost)
                .size(ButtonSize::Xs)
                .label(label)
                .disabled(disabled)
                .on_click(cx.listener(move |this, _, window, cx| this.jump(target, back, window, cx)))
        };
        let mut bar = div().flex().flex_wrap().items_center().justify_between().gap(px(8.)).text_xs()
            .child(
                div().flex().items_center().gap(px(6.))
                    .child(Button::new("only-diffs")
                        .variant(if core.only_diffs { ButtonVariant::Default } else { ButtonVariant::Outline })
                        .size(ButtonSize::Xs)
                        .label(if core.only_diffs { "✓ 只看差异" } else { "只看差异" })
                        .aria_label("切换只看差异行 Ctrl+Shift+D")
                        .on_click(cx.listener(|this, _, _, cx| this.toggle_only_diffs(cx))))
                    .when(core.only_diffs, |el| el.child(format!("{} 行", core.visible_rows.len())))
                    .child(jump_button("prev-diff", "上一处  Shift+F7", Navigation::Difference, true, diff_count == 0))
                    .child(diff_pill(format!("差异 {}/{diff_count}", core.differences.ordinal(focus)),
                        colors.muted, colors.muted_foreground))
                    .child(jump_button("next-diff", "下一处  F7", Navigation::Difference, false, diff_count == 0)),
            );
        let status = if self.searching {
            "搜索中…".to_owned()
        } else if !has_query {
            "搜索可见行列的左右值".to_owned()
        } else if search_count == 0 {
            "无匹配".to_owned()
        } else {
            format!("匹配 {}/{search_count}", core.matches.ordinal(focus))
        };
        let disabled = search_count == 0 && !self.searching;
        bar = bar.child(
            div().flex().items_center().gap(px(6.))
                .child(Input::new(&self.search_input)
                    .aria_label("全表搜索，Enter 下一项，Shift+Enter 上一项")
                    .w(px(208.)).h(px(26.)).text_xs())
                .child(div().text_color(colors.muted_foreground).child(status))
                .when(has_query, |el| {
                    el.child(jump_button("prev-match", "上一项  Shift+F3", Navigation::Search, true, disabled))
                        .child(jump_button("next-match", "下一项  F3", Navigation::Search, false, disabled))
                        .child(Button::new("clear-search").variant(ButtonVariant::Ghost).size(ButtonSize::Xs)
                            .label("清空").on_click(cx.listener(|this, _, window, cx| this.clear_search(window, cx))))
                }),
        );
        bar
    }
}

impl Render for App {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.sync_split_scroll(cx);
        let theme = UiTheme::read(cx).clone();
        let appearance = UiTheme::appearance(cx);
        let colors = theme.colors.clone();
        let mono_font = theme.fonts.mono.clone();
        let palette = DiffPalette::from_theme(&theme);
        let browse_left = cx.listener(|this, _, window, cx| this.choose_folder(0, window, cx));
        let browse_right = cx.listener(|this, _, window, cx| this.choose_folder(1, window, cx));
        let clear_left = cx.listener(|this, _, window, cx| this.clear_side(0, window, cx));
        let clear_right = cx.listener(|this, _, window, cx| this.clear_side(1, window, cx));
        let clear_filters = cx.listener(|this, _, _, cx| this.clear_all_filters(cx));
        let show_all_cols = cx.listener(|this, _, _, cx| this.show_all_columns(cx));
        let copy_mode = self.default_copy_mode();
        let copy_selected = cx.listener(move |this, _, window, cx| {
            this.copy_selection(copy_mode, false, window, cx);
        });
        let reset_tolerance = cx.listener(|this, _, window, cx| this.reset_tolerance(window, cx));
        let switch_unified = cx.listener(|this, _, window, cx| this.set_view_mode(DiffViewMode::Unified, window, cx));
        let switch_split = cx.listener(|this, _, window, cx| this.set_view_mode(DiffViewMode::Split, window, cx));
        let has_left = self.sides[0].selected(cx).is_some();
        let has_right = self.sides[1].selected(cx).is_some();
        let any_selected = has_left || has_right;
        let compared_sides = (self.compared_paths.0.is_some(), self.compared_paths.1.is_some());
        let left_file_label = self
            .compared_paths
            .0
            .as_deref()
            .map(file_name)
            .unwrap_or_else(|| "空数据集".into());
        let right_file_label = self
            .compared_paths
            .1
            .as_deref()
            .map(file_name)
            .unwrap_or_else(|| "空数据集".into());
        let copy_feedback_text = self.copy_feedback.as_ref().map(|(_, msg)| msg.clone());
        let (column_counts, row_counts) = match &self.grids {
            Some(grids) => {
                let core = grids.core.borrow();
                (
                    Some((
                        core.data.visible_column_count(),
                        core.data.columns.len(),
                        core.data.hidden_column_count(),
                    )),
                    (core.data.left.rows, core.data.right.rows),
                )
            }
            None => (None, (0, 0)),
        };
        // Narrow windows put the toolbar on a separate line below the summary.
        let narrow = window.viewport_size().width < px(1200.);
        let small = window.viewport_size().width < px(800.);
        let compact = self.grids.is_some() && window.viewport_size().height < px(if narrow { 740. } else { 680. });
        let status_bar = match &self.grids {
            Some(grids) => {
                let core = grids.core.borrow();
                let filter_info = (core.active_filter_count(), core.visible_rows.len());
                let selected_count = core
                    .selection
                    .selected_count(core.visible_rows.len(), core.visible_cols.len());
                diff_summary_bar(
                    &core.data,
                    compared_sides,
                    filter_info,
                    (selected_count, copy_feedback_text),
                    palette,
                    &colors,
                    clear_filters,
                    show_all_cols,
                    copy_selected,
                )
                .into_any_element()
            }
            None => div().text_color(colors.muted_foreground).child(self.status.clone()).into_any_element(),
        };
        let hint = if self.comparison.running() {
            Some("正在刷新…")
        } else if any_selected {
            Some("已开启本地变动自动刷新")
        } else {
            None
        };
        let detail_hex_mode = self.prefs.detail_hex_mode;
        let toggle_detail_hex = cx.listener(|this, _, _, cx| {
            this.prefs.detail_hex_mode = !this.prefs.detail_hex_mode;
            this.settings.schedule(&this.prefs, cx);
            cx.notify();
        });
        let detail = self.grids.as_ref().zip(self.selected_cell).and_then(|(grids, (row, col))| {
            let core = grids.core.borrow();
            let data = &core.data;
            let column = data.columns.get(col)?;
            let (left_cell, right_cell) = data.cells(row, col);
            let (left_fmt, right_fmt) = data.column_formats(col);
            let diff = data.cell_diff(row, col);
            let num_delta = match (left_cell, right_cell) {
                (Some(Cell::Number(a)), Some(Cell::Number(b))) if a != b && a.is_finite() && b.is_finite() => {
                    Some((a - b).abs())
                }
                _ => None,
            };
            let (left_side, right_side) = build_detail_sides(
                left_cell,
                right_cell,
                diff,
                left_fmt,
                right_fmt,
                detail_hex_mode,
            );
            Some((
                format!("{} · {}", data.row_detail_label(row), column.name),
                diff,
                num_delta,
                left_side,
                right_side,
            ))
        });
        let filter_overlay = match self.filter_popup.as_ref() {
            Some(popup) => Some(render_filter_popup(popup, window.viewport_size(), &theme, cx)),
            None => None,
        };
        let cell_menu_overlay = self
            .cell_menu
            .as_ref()
            .map(|menu| render_cell_context_menu(menu, window.viewport_size(), &theme, cx));
        let column_chooser_overlay = self.column_chooser.as_ref().map(|popup| {
                if let ChooserMode::Batch { issues_only, use_keys } = popup.mode {
                    return self.render_batch(popup, issues_only, use_keys, window.viewport_size(), &theme, cx);
                }
                let grids = self.grids.as_ref().expect("grid chooser requires data");
                let snapshot = {
                    let core = grids.core.borrow();
                    let data = &core.data;
                    match &popup.mode {
                        ChooserMode::Keys(keys) => return render_key_chooser(popup, keys, data, window.viewport_size(), &theme, cx),
                        ChooserMode::Metadata { .. } => return render_metadata(popup, &data.properties, window.viewport_size(), &theme, palette, cx),
                        ChooserMode::Visibility => {}
                        ChooserMode::Batch { .. } => unreachable!(),
                    }
                    ColumnChooserSnapshot {
                        total_cols: data.columns.len(),
                        visible_total: data.visible_column_count(),
                        hidden_total: data.hidden_column_count(),
                        items: data
                            .columns
                            .iter()
                            .map(|col| {
                                let upper = col.name.to_ascii_uppercase();
                                let hidden = data.is_upper_hidden(&upper);
                                (col.name.clone(), upper, hidden, col.diff, col.changed_cells)
                            })
                            .collect(),
                    }
                };
                render_column_chooser_popup(
                    popup,
                    snapshot,
                    window.viewport_size(),
                    &theme,
                    palette,
                    cx,
                ).into_any_element()
            },
        );
        let column_chooser_open = matches!(self.column_chooser.as_ref().map(|p| &p.mode), Some(ChooserMode::Visibility));
        let toggle_column_chooser = cx.listener(|this, event: &ClickEvent, window, cx| {
            this.toggle_column_chooser(ChooserMode::Visibility, event.position(), window, cx);
        });
        let update_button = update_title_button(
            &self.update,
            &colors,
            cx.listener(|this, _, window, cx| this.check_update(window, cx)),
            cx.listener(|this, _, window, cx| this.start_update(window, cx)),
            cx.listener(|this, _, window, cx| this.retry_update(window, cx)),
        );
        let release_url = self
            .update
            .release
            .as_ref()
            .map(|release| release.html_url.clone())
            .unwrap_or_default();
        let update_banner = update_banner(
            &self.update,
            &colors,
            cx.listener(|this, _, window, cx| this.start_update(window, cx)),
            cx.listener(|this, _, window, cx| this.retry_update(window, cx)),
            cx.listener(|this, _, _, cx| this.dismiss_update(cx)),
            move |_: &ClickEvent, _: &mut Window, _: &mut GpuiApp| open_in_browser(&release_url),
        );
        div().relative().size_full().flex().flex_col()
            .bg(colors.background).text_color(colors.foreground)
            .capture_any_mouse_down(cx.listener(|this, _, _, _| this.pending_search = None))
            .capture_any_mouse_up(cx.listener(|this, _, _, cx| this.end_cell_drag(cx)))
            .on_mouse_up_out(MouseButton::Left, cx.listener(|this, _, _, cx| this.end_cell_drag(cx)))
            .capture_key_down(cx.listener(Self::on_capture_key_down))
            .child(
                TitleBar::new()
                    .page(true)
                    .child(
                        gpui_kit::img(app_logo())
                            .w(px(20.))
                            .h(px(20.))
                            .rounded(px(5.)),
                    )
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("SAS 数据集对比"))
                    .child(div().text_xs().text_color(colors.muted_foreground).child(format!("v{CURRENT_VERSION}")))
                    .child(div().flex_1())
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .mr(px(6.))
                            .when(cfg!(target_os = "windows"), |el| el.occlude())
                            .child(update_button),
                    )
                    .child(theme_switcher(appearance, &theme, cx)),
            )
            .child(
                div().flex_1().min_h_0().flex().flex_col().gap(px(12.)).p(px(16.))
                    .when(compact, |el| el.gap(px(5.)).p(px(6.)))
                    .children(update_banner)
                    .child(div().flex().gap(px(12.))
                        .child(folder_card("左侧数据集", &self.sides[0], true, has_left, self.choosing_folder, compact, colors.card, colors.border, palette, browse_left, clear_left))
                        .child(folder_card("右侧数据集", &self.sides[1], false, has_right, self.choosing_folder, compact, colors.card, colors.border, palette, browse_right, clear_right)))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_between()
                            .gap(px(12.))
                            .when(compact, |el| el.gap(px(4.)))
                            .child(div().id("diff-summary").min_w_0()
                                .when(self.grids.is_some(), |el| el.max_h(px(if compact { 56. } else { 96. })).overflow_y_scroll())
                                .when(narrow, |el| el.w_full())
                                .when(!narrow, |el| el.flex_1())
                                .when(!matches!(self.column_chooser.as_ref().map(|p| &p.mode), Some(ChooserMode::Batch { .. })), |el| {
                                    el.children(self.export_feedback(&theme, cx))
                                })
                                .when(narrow && self.comparison.running() && self.grids.is_some(), |el| {
                                    el.child(div().text_xs().text_color(colors.info).child("正在刷新…"))
                                })
                                .when_some(self.tolerance_error.filter(|_| narrow), |el, err| {
                                    el.child(div().text_xs().text_color(colors.destructive).child(err))
                                })
                                .when_some(self.settings.notice, |el, msg| {
                                    el.child(div().text_xs().text_color(colors.warning).child(msg))
                                })
                                .child(status_bar))
                            .child(
                                div()
                                    .flex()
                                    .flex_shrink_0()
                                    .items_center()
                                    .gap(px(if narrow { 4. } else { 8. }))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(6.))
                                            .child(
                                                div()
                                                    .flex_shrink_0()
                                                    .text_xs()
                                                    .text_color(colors.muted_foreground)
                                                    .child(if small { "精度 <" } else { "数值精度 <" }),
                                            )
                                            .child(
                                                Input::new(&self.tolerance_input)
                                                    .aria_label("数值比较精度")
                                                    .w(px(if narrow { 88. } else { 124. }))
                                                    .h(px(26.))
                                                    .text_xs()
                                                    .invalid(self.tolerance_error.is_some()),
                                            )
                                            .when(
                                                self.prefs.numeric_tolerance > 0.0 || self.tolerance_error.is_some(),
                                                |el| {
                                                    el.child(
                                                        Button::new("reset-tolerance")
                                                            .variant(ButtonVariant::Ghost)
                                                            .size(ButtonSize::Xs)
                                                            .label("精确")
                                                            .on_click(reset_tolerance),
                                                    )
                                                },
                                            )
                                            .when_some(self.tolerance_error.filter(|_| !narrow), |el, err| {
                                                el.child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(colors.destructive)
                                                        .child(err),
                                                )
                                            }),
                                    )
                                    .when_some(self.grids.as_ref(), |el, grids| {
                                        let core = grids.core.borrow();
                                        let data = &core.data;
                                        let count = self.comparison.keys(&data.keys).len();
                                        let label = if count == 0 { "主键".to_owned() } else { format!("主键 ({count})") };
                                        let changes = data.properties.has_changes();
                                        let variables = data.properties.changed_variables > 0 || data.properties.changed_fields == 0;
                                        el.child(Button::new("choose-keys").size(ButtonSize::Xs)
                                            .variant(if count > 0 { ButtonVariant::Default } else { ButtonVariant::Outline })
                                            .label(label).aria_label("选择单列或组合主键")
                                            .disabled(count == 0 && !data.columns.iter().any(|c| c.left.is_some() && c.right.is_some()))
                                            .on_click(cx.listener(|this, event: &ClickEvent, window, cx| {
                                                let Some(grids) = &this.grids else { return };
                                                let keys = this.comparison.keys(&grids.core.borrow().data.keys).to_vec();
                                                this.toggle_column_chooser(ChooserMode::Keys(keys), event.position(), window, cx);
                                            })))
                                            .child(Button::new("inspect-metadata").size(ButtonSize::Xs)
                                                .variant(ButtonVariant::Outline).aria_label("比较数据集元数据和变量属性")
                                                .label(if changes { "元数据 ≠" } else { "元数据" })
                                                .on_click(cx.listener(move |this, event: &ClickEvent, window, cx| {
                                                    let mode = ChooserMode::Metadata { variables, differences: false };
                                                    this.toggle_column_chooser(mode, event.position(), window, cx);
                                                })))
                                    })
                                    .when_some(column_counts, |el, (visible_cols, total_cols, hidden_cols)| {
                                        let label = if small {
                                            "列".to_owned()
                                        } else if hidden_cols > 0 {
                                            format!("列 ({visible_cols}/{total_cols})")
                                        } else {
                                            format!("列 ({total_cols})")
                                        };
                                        el.child(
                                            Button::new("toggle-column-chooser")
                                                .variant(if column_chooser_open || hidden_cols > 0 {
                                                    ButtonVariant::Outline
                                                } else {
                                                    ButtonVariant::Ghost
                                                })
                                                .size(ButtonSize::Xs)
                                                .aria_label("管理显示或隐藏列")
                                                .on_click(toggle_column_chooser)
                                                .child(
                                                    div()
                                                        .flex()
                                                        .items_center()
                                                        .gap(px(4.))
                                                        .child(
                                                            svg()
                                                                .path("icons/lucide/columns-3.svg")
                                                                .size(px(12.))
                                                                .text_color(if hidden_cols > 0 || column_chooser_open {
                                                                    colors.info
                                                                } else {
                                                                    colors.foreground
                                                                }),
                                                        )
                                                        .child(label),
                                                ),
                                        )
                                    })
                                    .child(Button::new("compare-folders").variant(ButtonVariant::Outline).size(ButtonSize::Xs)
                                        .label(if self.batch.task.is_some() { "批量中…" } else if small { "批量" } else { "批量比较" })
                                        .aria_label("批量比较左右文件夹的同名 SAS 文件")
                                        .disabled(self.choosing_folder || self.sides.iter().any(|s| s.dir.is_none()))
                                        .on_click(cx.listener(|this, event: &ClickEvent, window, cx| {
                                            let mode = ChooserMode::Batch { issues_only: false, use_keys: !this.batch.options.keys.is_empty() };
                                            this.toggle_column_chooser(mode, event.position(), window, cx);
                                        })))
                                    .when(self.grids.is_some(), |el| el.child(Button::new("export-current")
                                        .variant(ButtonVariant::Outline).size(ButtonSize::Xs)
                                        .label(if small { "Excel" } else { "导出 Excel" })
                                        .aria_label("导出当前可见行列的差异和全部属性差异")
                                        .disabled(!self.can_export(false))
                                        .on_click(cx.listener(|this, _, window, cx| this.export_excel(false, window, cx)))))
                                    .child(view_mode_switcher(
                                        self.prefs.view_mode,
                                        &theme,
                                        switch_unified,
                                        switch_split,
                                    ))
                                    .children(hint.filter(|_| !narrow).map(|text| {
                                        div()
                                            .flex_shrink_0()
                                            .text_xs()
                                            .text_color(colors.muted_foreground)
                                            .child(text)
                                    })),
                            ),
                    )
                    .children(self.grids.as_ref().map(|grids| self.navigation_bar(&grids.core.borrow(), &colors, cx)))
                    .child(div().flex_1().min_h_0().min_w_0().overflow_hidden().child(match &self.grids {
                        Some(grids) => match self.prefs.view_mode {
                            DiffViewMode::Unified => DataTable::new(&grids.unified)
                                .accessibility_label("SAS 数据集差异表")
                                .into_any_element(),
                            DiffViewMode::Split => div()
                                .id("split-diff-container")
                                .size_full()
                                .flex()
                                .gap(px(10.))
                                .on_scroll(cx.listener(|this, _, _, cx| this.sync_split_scroll(cx)))
                                .child(
                                    div()
                                        .id("split-left-pane")
                                        .flex_1()
                                        .min_w_0()
                                        .h_full()
                                        .flex()
                                        .flex_col()
                                        .gap(px(4.))
                                        .child(
                                            div()
                                                .flex()
                                                .flex_shrink_0()
                                                .items_center()
                                                .gap(px(6.))
                                                .px(px(2.))
                                                .text_xs()
                                                .child(diff_pill("-", palette.removed_bg, palette.removed_fg))
                                                .child(div().font_weight(FontWeight::SEMIBOLD).child("左侧"))
                                                .child(div().flex_1().min_w_0().truncate().text_color(colors.muted_foreground).child(left_file_label))
                                                .child(div().flex_shrink_0().text_color(colors.muted_foreground).child(format!("{} 行", row_counts.0))),
                                        )
                                        .child(
                                            div()
                                                .flex_1()
                                                .min_h_0()
                                                .min_w_0()
                                                .overflow_hidden()
                                                .child(DataTable::new(&grids.split_left).accessibility_label("左侧 SAS 数据集")),
                                        ),
                                )
                                .child(
                                    div()
                                        .id("split-right-pane")
                                        .flex_1()
                                        .min_w_0()
                                        .h_full()
                                        .flex()
                                        .flex_col()
                                        .gap(px(4.))
                                        .child(
                                            div()
                                                .flex()
                                                .flex_shrink_0()
                                                .items_center()
                                                .gap(px(6.))
                                                .px(px(2.))
                                                .text_xs()
                                                .child(diff_pill("+", palette.added_bg, palette.added_fg))
                                                .child(div().font_weight(FontWeight::SEMIBOLD).child("右侧"))
                                                .child(div().flex_1().min_w_0().truncate().text_color(colors.muted_foreground).child(right_file_label))
                                                .child(div().flex_shrink_0().text_color(colors.muted_foreground).child(format!("{} 行", row_counts.1))),
                                        )
                                        .child(
                                            div()
                                                .flex_1()
                                                .min_h_0()
                                                .min_w_0()
                                                .overflow_hidden()
                                                .child(DataTable::new(&grids.split_right).accessibility_label("右侧 SAS 数据集")),
                                        ),
                                )
                                .into_any_element(),
                        },
                        None => div().size_full().flex().items_center().justify_center()
                            .rounded(px(8.)).border_1().border_color(colors.border)
                            .text_color(colors.muted_foreground).child(if self.comparison.running() {
                                "正在比较…"
                            } else { "选择任意一侧 SAS 文件后将自动比较" }).into_any_element(),
                    }))
                    .children(detail.map(|(label, diff, num_delta, left_side, right_side)| {
                        let within_tol = diff == CellDiff::Same && num_delta.is_some();
                        let (badge_label, badge_bg, badge_fg) = if within_tol {
                            ("精度内一致", colors.info.opacity(0.14), colors.info)
                        } else {
                            match diff {
                                CellDiff::Changed => ("值变更", palette.changed_bg, palette.changed_fg),
                                CellDiff::LeftOnly => ("仅左", palette.removed_bg, palette.removed_fg),
                                CellDiff::RightOnly => ("仅右", palette.added_bg, palette.added_fg),
                                CellDiff::Same => ("一致", colors.muted, colors.muted_foreground),
                            }
                        };
                        let has_left = left_side.segments.is_some();
                        let has_right = right_side.segments.is_some();
                        let left_title = if diff != CellDiff::Same && has_left { "- 左侧值" } else { "左侧值" };
                        let right_title = if diff != CellDiff::Same && has_right { "+ 右侧值" } else { "右侧值" };
                        div().flex().flex_col().gap(px(4.)).flex_shrink_0()
                            .child(
                                div().flex().items_center().gap(px(8.))
                                    .child(div().font_weight(FontWeight::SEMIBOLD).child(label))
                                    .child(diff_pill(badge_label, badge_bg, badge_fg))
                                    .child(
                                        Button::new("toggle-detail-hex")
                                            .size(ButtonSize::Xs)
                                            .variant(if detail_hex_mode {
                                                ButtonVariant::Default
                                            } else {
                                                ButtonVariant::Outline
                                            })
                                            .aria_label("切换字符与 Hex 编码显示")
                                            .label("字符-Hex")
                                            .on_click(toggle_detail_hex),
                                    )
                                    .when_some(num_delta, |el, delta| {
                                        el.child(
                                            div()
                                                .text_xs()
                                                .text_color(colors.muted_foreground)
                                                .child(format!("Δ = {delta:.3e}")),
                                        )
                                    }),
                            )
                            .child(div().flex().gap(px(12.))
                                .child(value_detail("left-value-detail", left_title, left_side, true, diff, detail_hex_mode, compact, palette, &colors, mono_font.clone()))
                                .child(value_detail("right-value-detail", right_title, right_side, false, diff, detail_hex_mode, compact, palette, &colors, mono_font.clone())))
                    }))
                    .when(!compact, |el| el.child(legend_bar(palette, colors.muted_foreground))),
            )
            .when_some(filter_overlay, |root, overlay| root.child(overlay))
            .when_some(column_chooser_overlay, |root, overlay| root.child(overlay))
            .when_some(cell_menu_overlay, |root, overlay| root.child(overlay))
    }
}

fn checkbox_box(checked: bool, indeterminate: bool, theme: &UiTheme) -> Div {
    let active = checked || indeterminate;
    div()
        .flex_none()
        .w(px(14.))
        .h(px(14.))
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(3.))
        .border_1()
        .border_color(if active { theme.colors.primary } else { theme.colors.input })
        .bg(if active { theme.colors.primary } else { theme.colors.background })
        .when(checked, |d| {
            d.child(svg().path("icons/lucide/check.svg").size(px(10.)).text_color(theme.colors.primary_foreground))
        })
        .when(!checked && indeterminate, |d| {
            d.child(svg().path("icons/lucide/minus.svg").size(px(10.)).text_color(theme.colors.primary_foreground))
        })
}

fn render_filter_popup(
    popup: &FilterPopup,
    viewport: gpui_kit::Size<Pixels>,
    theme: &UiTheme,
    cx: &mut Context<App>,
) -> impl IntoElement + use<> {
    let colors = &theme.colors;
    let popup_w = 296.0_f32;
    let estimated_h = 380.0_f32;
    let vw = f32::from(viewport.width);
    let vh = f32::from(viewport.height);
    let left = (f32::from(popup.anchor.x) - popup_w + 18.0)
        .min((vw - popup_w - 8.0).max(8.0))
        .max(8.0);
    let top = (f32::from(popup.anchor.y) + 12.0)
        .min((vh - estimated_h - 8.0).max(40.0))
        .max(40.0);

    let tri = popup.all_visible_checked();
    let visible = popup.visible_options();
    let visible_total = visible.len();
    let visible_checked = visible.iter().filter(|opt| popup.checked.contains(&opt.key)).count();
    let hover_bg = colors.accent;

    let mut modes = div().flex().flex_wrap().gap(px(4.)).px(px(10.));
    for (i, mode) in FilterMatchMode::ALL.iter().enumerate() {
        let active = popup.match_mode == *mode;
        let mode_val = *mode;
        modes = modes.child(
            div()
                .id(("filter-mode", i))
                .px(px(7.))
                .py(px(2.))
                .rounded(theme.radius.sm)
                .border_1()
                .border_color(if active { colors.info } else { colors.border })
                .bg(if active { colors.info.opacity(0.14) } else { colors.background })
                .text_color(if active { colors.info } else { colors.foreground })
                .text_xs()
                .cursor_pointer()
                .on_click(cx.listener(move |this, _, _, cx| this.set_filter_mode(mode_val, cx)))
                .child(mode.label()),
        );
    }

    let mut list_items: Vec<AnyElement> = Vec::new();
    let list_h = if visible.is_empty() {
        list_items.push(
            div()
                .flex_shrink_0()
                .px(px(10.))
                .py(px(8.))
                .text_xs()
                .text_color(colors.muted_foreground)
                .child("没有匹配的值")
                .into_any_element(),
        );
        36.0
    } else {
        for (i, opt) in visible.iter().take(MAX_FILTER_LIST_RENDERED).enumerate() {
            let checked = popup.checked.contains(&opt.key);
            let display = if opt.value.is_empty() {
                "(空白)".to_owned()
            } else {
                opt.value.clone()
            };
            let toggle_key = opt.key.clone();
            let count_text = opt.count.to_string();
            list_items.push(
                div()
                    .id(("filter-item", i))
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .h(px(24.))
                    .mx(px(4.))
                    .px(px(6.))
                    .rounded(theme.radius.sm)
                    .cursor_pointer()
                    .text_xs()
                    .hover(move |s| s.bg(hover_bg))
                    .on_click(cx.listener(move |this, _, _, cx| this.toggle_filter_value(&toggle_key, cx)))
                    .child(checkbox_box(checked, false, theme))
                    .child(div().min_w_0().flex_1().truncate().child(display))
                    .child(div().flex_shrink_0().text_color(colors.muted_foreground).child(count_text))
                    .into_any_element(),
            );
        }
        let has_overflow = visible_total > MAX_FILTER_LIST_RENDERED;
        if has_overflow {
            list_items.push(
                div()
                    .flex_shrink_0()
                    .px(px(10.))
                    .py(px(4.))
                    .text_xs()
                    .text_color(colors.muted_foreground)
                    .child(format!(
                        "已显示前 {MAX_FILTER_LIST_RENDERED} / {visible_total} 项，请用搜索缩小范围"
                    ))
                    .into_any_element(),
            );
        }
        let rendered_rows = visible_total.min(MAX_FILTER_LIST_RENDERED) + usize::from(has_overflow);
        ((rendered_rows as f32) * 24.0 + 8.0).min(210.0)
    };

    let list_area = div()
        .relative()
        .w_full()
        .h(px(list_h))
        .overflow_hidden()
        .child(
            div()
                .id("filter-value-list")
                .size_full()
                .track_scroll(&popup.scroll_handle)
                .overflow_y_scroll()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .min_w_full()
                        .py(px(4.))
                        .pr(px(10.))
                        .children(list_items),
                ),
        )
        .child(
            scroll_area_scrollbar_for("filter-value-scrollbar", &popup.scroll_handle, cx)
                .mode(ScrollbarMode::Always),
        );

    deferred(
        div()
            .id("filter-backdrop")
            .absolute()
            .inset_0()
            .occlude()
            .on_scroll(|_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Left, cx.listener(|this, _, _, cx| {
                this.close_filter_popup(cx);
            }))
            .child(
                div()
                    .id("filter-popup")
                    .absolute()
                    .left(px(left))
                    .top(px(top))
                    .w(px(popup_w))
                    .occlude()
                    .bg(colors.popover)
                    .text_color(colors.popover_foreground)
                    .border_1()
                    .border_color(colors.border)
                    .rounded(theme.radius.lg)
                    .shadow(theme.shadows.lg.to_vec())
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .py(px(8.))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .px(px(10.))
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .truncate()
                                .child(format!("{} · 筛选", popup.title)),
                        )
                        .child(
                            div()
                                .flex_shrink_0()
                                .text_xs()
                                .text_color(colors.muted_foreground)
                                .child(format!("{visible_total} 项")),
                        ),
                )
                .child(
                    div()
                        .px(px(10.))
                        .child(Input::new(&popup.search_input).aria_label("筛选值").h(px(28.)).text_xs()),
                )
                .child(modes)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .px(px(10.))
                        .child(
                            Button::new("filter-sort-asc")
                                .variant(ButtonVariant::Outline)
                                .size(ButtonSize::Xs)
                                .aria_label("升序排序")
                                .on_click(cx.listener(|this, _, _, cx| this.sort_filter_options(true, cx)))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(4.))
                                        .child(svg().path("icons/lucide/arrow-up.svg").size(px(12.)).text_color(colors.foreground))
                                        .child("A-Z"),
                                ),
                        )
                        .child(
                            Button::new("filter-sort-desc")
                                .variant(ButtonVariant::Outline)
                                .size(ButtonSize::Xs)
                                .aria_label("降序排序")
                                .on_click(cx.listener(|this, _, _, cx| this.sort_filter_options(false, cx)))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(4.))
                                        .child(svg().path("icons/lucide/arrow-down.svg").size(px(12.)).text_color(colors.foreground))
                                        .child("Z-A"),
                                ),
                        ),
                )
                .child(
                    div()
                        .id("filter-select-all")
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .h(px(26.))
                        .px(px(10.))
                        .border_t_1()
                        .border_b_1()
                        .border_color(colors.border)
                        .cursor_pointer()
                        .text_xs()
                        .hover(move |s| s.bg(hover_bg))
                        .on_click(cx.listener(|this, _, _, cx| this.toggle_filter_all(cx)))
                        .child(checkbox_box(tri == Some(true), tri.is_none(), theme))
                        .child(div().flex_1().child("全选"))
                        .child(div().text_color(colors.muted_foreground).child(format!("{visible_checked}/{visible_total}"))),
                )
                .child(list_area)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .px(px(10.))
                        .pt(px(4.))
                        .border_t_1()
                        .border_color(colors.border)
                        .child(
                            Button::new("filter-clear")
                                .variant(ButtonVariant::Ghost)
                                .size(ButtonSize::Xs)
                                .label("清除")
                                .on_click(cx.listener(|this, _, _, cx| this.clear_filter_popup(cx))),
                        )
                        .child(div().flex_1())
                        .child(
                            Button::new("filter-cancel")
                                .variant(ButtonVariant::Outline)
                                .size(ButtonSize::Xs)
                                .label("取消")
                                .on_click(cx.listener(|this, _, _, cx| this.close_filter_popup(cx))),
                        )
                        .child(
                            Button::new("filter-ok")
                                .variant(ButtonVariant::Default)
                                .size(ButtonSize::Xs)
                                .label("确定")
                                .on_click(cx.listener(|this, _, _, cx| this.apply_filter_popup(cx))),
                        ),
                ),
        ),
    )
    .with_priority(POPUP_PRIORITY)
}

const SEGMENTED_SPRING: SpringConfig = SpringConfig::new(400.0, 36.0, 1.0);
const SEGMENTED_PAD: f32 = 2.0;
const SEGMENTED_GAP: f32 = 2.0;
const SEGMENTED_ITEM_H: f32 = 22.0;

struct SegmentedItem {
    id: &'static str,
    label: &'static str,
    icon: Option<&'static str>,
    width: f32,
    on_click: Box<dyn Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static>,
}

fn segmented_thumb_rect(widths: &[f32], pad: f32, gap: f32, pos: f32) -> (f32, f32) {
    if widths.is_empty() {
        return (pad, 0.0);
    }
    let last = widths.len() - 1;
    let clamped = pos.clamp(0.0, last as f32);
    let lo = (clamped.floor() as usize).min(last);
    let hi = (lo + 1).min(last);
    let t = clamped - lo as f32;
    let x_lo = pad + widths[..lo].iter().map(|w| w + gap).sum::<f32>();
    let x_hi = if hi == lo {
        x_lo
    } else {
        x_lo + widths[lo] + gap
    };
    (x_lo + (x_hi - x_lo) * t, widths[lo] + (widths[hi] - widths[lo]) * t)
}

fn segmented_control(
    thumb_id: &'static str,
    items: Vec<SegmentedItem>,
    active_index: usize,
    theme: &UiTheme,
) -> Div {
    let colors = &theme.colors;
    let is_dark = theme.mode == ThemeMode::Dark;
    let widths: Vec<f32> = items.iter().map(|item| item.width).collect();
    let clamped_active = active_index.min(items.len().saturating_sub(1));
    let (track_bg, track_border, thumb_bg, thumb_border) = if is_dark {
        (
            rgb(0x15171b),
            colors.border.opacity(0.9),
            colors.accent,
            colors.foreground.opacity(0.14),
        )
    } else {
        (
            colors.muted,
            colors.border.opacity(0.65),
            colors.background,
            colors.border.opacity(0.6),
        )
    };
    let thumb_shadow = theme.shadows.sm.to_vec();
    let thumb = div()
        .absolute()
        .top(px(SEGMENTED_PAD))
        .h(px(SEGMENTED_ITEM_H))
        .rounded(px(6.))
        .bg(thumb_bg)
        .border_1()
        .border_color(thumb_border)
        .shadow(thumb_shadow)
        .with_spring(
            thumb_id,
            SpringAnimation::new(SEGMENTED_SPRING)
                .to(clamped_active as f32)
                .with_epsilon(0.0005),
            move |el, pos| {
                let (x, w) = segmented_thumb_rect(&widths, SEGMENTED_PAD, SEGMENTED_GAP, pos);
                el.left(px(x)).w(px(w))
            },
        );
    div()
        .relative()
        .flex()
        .flex_shrink_0()
        .items_center()
        .gap(px(SEGMENTED_GAP))
        .p(px(SEGMENTED_PAD))
        .rounded(px(8.))
        .bg(track_bg)
        .border_1()
        .border_color(track_border)
        .child(thumb)
        .children(items.into_iter().enumerate().map(|(ix, item)| {
            let active = ix == clamped_active;
            let text_color = if active {
                colors.foreground
            } else {
                colors.muted_foreground
            };
            let hover_fg = colors.foreground;
            div()
                .id(item.id)
                .relative()
                .flex()
                .items_center()
                .justify_center()
                .gap(px(4.))
                .w(px(item.width))
                .h(px(SEGMENTED_ITEM_H))
                .rounded(px(6.))
                .cursor_pointer()
                .text_xs()
                .text_color(text_color)
                .when(active, |el| el.font_weight(FontWeight::MEDIUM))
                .when(!active, |el| el.hover(move |s| s.text_color(hover_fg)))
                .when_some(item.icon, |el, path| {
                    el.child(svg().path(path).size(px(12.)).text_color(text_color))
                })
                .child(div().whitespace_nowrap().child(item.label))
                .on_click(item.on_click)
        }))
}

fn theme_switcher(current: Appearance, theme: &UiTheme, cx: &Context<App>) -> impl IntoElement {
    let options = [
        ("theme-light", "浅色", "icons/lucide/sun.svg", 60.0, Appearance::Light),
        ("theme-dark", "深色", "icons/lucide/moon.svg", 60.0, Appearance::Dark),
        (
            "theme-system",
            "跟随系统",
            "icons/lucide/monitor.svg",
            88.0,
            Appearance::System,
        ),
    ];
    let active_index = match current {
        Appearance::Light => 0,
        Appearance::Dark => 1,
        Appearance::System => 2,
    };
    let items = options
        .into_iter()
        .map(|(id, label, icon, width, target)| SegmentedItem {
            id,
            label,
            icon: Some(icon),
            width,
            on_click: Box::new(cx.listener(move |this, _, _, cx| this.set_appearance(target, cx))),
        })
        .collect();
    segmented_control("theme-segmented-thumb", items, active_index, theme)
        .mr(px(4.))
        .when(cfg!(target_os = "windows"), |el| el.occlude())
}

fn view_mode_switcher(
    current: DiffViewMode,
    theme: &UiTheme,
    switch_unified: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
    switch_split: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
) -> impl IntoElement {
    let active_index = match current {
        DiffViewMode::Unified => 0,
        DiffViewMode::Split => 1,
    };
    let items = vec![
        SegmentedItem {
            id: "view-mode-unified",
            label: "单表",
            icon: Some("icons/lucide/table.svg"),
            width: 60.0,
            on_click: Box::new(switch_unified),
        },
        SegmentedItem {
            id: "view-mode-split",
            label: "左右双表",
            icon: Some("icons/lucide/columns-2.svg"),
            width: 88.0,
            on_click: Box::new(switch_split),
        },
    ];
    segmented_control("view-mode-segmented-thumb", items, active_index, theme)
}

struct ComparisonPanel {
    title: String,
    width: f32,
    header: Div,
    rows: Vec<AnyElement>,
    pages: usize,
    actions: Div,
}

impl ComparisonPanel {
    fn render(
        self, popup: &ColumnChooserPopup, viewport: gpui_kit::Size<Pixels>, theme: &UiTheme, cx: &mut Context<App>,
    ) -> AnyElement {
        let colors = &theme.colors;
        let width = self.width.min(f32::from(viewport.width) - 32.);
        let height = 650_f32.min(f32::from(viewport.height) - 64.);
        let pages = self.pages.max(1);
        let page = popup.page.min(pages - 1);
        let page_button = |id: &'static str, label: &'static str, target: usize| {
            Button::new(id).variant(ButtonVariant::Ghost).size(ButtonSize::Xs).label(label)
                .disabled(target == page || target >= pages)
                .on_click(cx.listener(move |this, _, _, cx| {
                    if let Some(popup) = &mut this.column_chooser {
                        popup.page = target;
                        popup.scroll_handle.set_offset(point(px(0.), px(0.)));
                        cx.notify();
                    }
                }))
        };
        let panel = div().id("comparison-panel").absolute().occlude()
            .left(px((f32::from(viewport.width) - width) / 2.))
            .top(px((f32::from(viewport.height) - height) / 2. + 12.))
            .w(px(width)).h(px(height)).p(px(14.)).flex().flex_col().gap(px(8.)).text_xs()
            .bg(colors.popover).text_color(colors.popover_foreground).border_1().border_color(colors.border)
            .rounded(theme.radius.lg).shadow(theme.shadows.lg.to_vec())
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .child(div().flex().flex_shrink_0().items_center().gap(px(12.))
                .child(div().flex_1().min_w_0().text_sm().font_weight(FontWeight::SEMIBOLD).child(self.title))
                .child(Input::new(&popup.search_input).aria_label("搜索属性或列名").w(px(210.)).h(px(28.)).text_xs()))
            .child(self.header.flex_shrink_0())
            .child(div().relative().flex_1().min_h_0().overflow_hidden()
                .child(div().size_full().id("comparison-list").track_scroll(&popup.scroll_handle).overflow_y_scroll()
                    .child(div().flex().flex_col().pr(px(12.)).children(self.rows)))
                .child(scroll_area_scrollbar_for("comparison-scrollbar", &popup.scroll_handle, cx).mode(ScrollbarMode::Always)))
            .child(div().flex().items_center().flex_shrink_0().gap(px(6.)).pt(px(8.)).border_t_1().border_color(colors.border)
                .when(pages > 1, |el| el.child(page_button("panel-prev", "上一页", page.saturating_sub(1)))
                    .child(format!("{} / {pages}", page + 1)).child(page_button("panel-next", "下一页", page + 1)))
                .child(div().flex_1()).child(self.actions.flex().items_center().gap(px(6.)))
                .child(Button::new("close-panel").variant(ButtonVariant::Outline).size(ButtonSize::Xs).label("关闭")
                    .on_click(cx.listener(|this, _, window, cx| this.dismiss_comparison_panel(window, cx)))));
        deferred(div().id("comparison-backdrop").absolute().inset_0().occlude().bg(rgb(0x000000).opacity(0.20))
            .on_scroll(|_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Left, cx.listener(|this, _, window, cx| this.dismiss_comparison_panel(window, cx)))
            .on_mouse_down(MouseButton::Right, cx.listener(|this, _, window, cx| this.dismiss_comparison_panel(window, cx)))
            .child(panel)).with_priority(POPUP_PRIORITY).into_any_element()
    }
}

impl App {
    fn render_batch(
        &self, popup: &ColumnChooserPopup, issues_only: bool, use_keys: bool,
        viewport: gpui_kit::Size<Pixels>, theme: &UiTheme, cx: &mut Context<Self>,
    ) -> AnyElement {
        let colors = &theme.colors;
        let batch = &self.batch;
        let running = batch.task.is_some();
        let keys = self.batch_keys();
        let needle = popup.search.trim().to_lowercase();
        let matched: Vec<_> = batch.results.iter().enumerate()
            .filter(|(_, r)| !issues_only || r.has_issue())
            .filter(|(_, r)| needle.is_empty() || r.pair.name().to_lowercase().contains(&needle)
                || r.status().contains(&needle) || r.note().to_lowercase().contains(&needle))
            .collect();
        let pages = matched.len().div_ceil(MAX_FILTER_LIST_RENDERED);
        let start = popup.page.min(pages.saturating_sub(1)) * MAX_FILTER_LIST_RENDERED;
        let mut rows = Vec::new();
        for (i, result) in matched.into_iter().skip(start).take(MAX_FILTER_LIST_RENDERED) {
            let fg = if result.outcome.is_err() { colors.destructive } else if result.has_issue() { colors.info }
                else { colors.muted_foreground };
            let counts = match &result.outcome {
                Ok(Some(s)) => format!("行 {}/{} · 差异格 {} · 变量 {} · 属性 {}", s.rows[0], s.rows[1], s.diff_count, s.variables, s.fields),
                _ => String::new(),
            };
            rows.push(div().flex().flex_col().flex_shrink_0().gap(px(3.)).py(px(6.)).border_b_1().border_color(colors.border)
                .child(div().flex().items_center().gap(px(8.))
                    .child(div().flex_1().min_w_0().font_weight(FontWeight::SEMIBOLD).child(result.pair.name()))
                    .child(div().text_color(fg).child(result.status()))
                    .child(div().text_color(colors.muted_foreground).child(counts))
                    .child(Button::new(("batch-open", i)).variant(ButtonVariant::Outline).size(ButtonSize::Xs).label("查看")
                        .disabled(result.outcome.is_err() || batch.options.tolerance != self.prefs.numeric_tolerance || self.tolerance_error.is_some())
                        .on_click(cx.listener(move |this, _, window, cx| this.open_batch_result(i, window, cx)))))
                .when(!result.note().is_empty(), |el| el.child(div().text_color(fg).child(result.note().to_owned())))
                .into_any_element());
        }
        if rows.is_empty() && !running {
            rows.push(div().p(px(12.)).text_color(colors.muted_foreground).child(if batch.results.is_empty() {
                "点击「开始比较」扫描两侧文件夹。同名文件忽略大小写配对，仅单侧存在的文件单独列出。"
            } else { "没有匹配的文件" }).into_any_element());
        }
        let mut unmatched = 0;
        let mut errors = 0;
        let mut changed = 0;
        for row in &batch.results {
            match &row.outcome {
                Ok(None) => unmatched += 1,
                Err(_) => errors += 1,
                Ok(Some(s)) => changed += usize::from(s.has_issue()),
            }
        }
        let toggle = |issues_only, use_keys| cx.listener(move |this, _, _, cx| {
            if let Some(popup) = &mut this.column_chooser {
                popup.mode = ChooserMode::Batch { issues_only, use_keys };
                popup.page = 0;
                popup.scroll_handle.set_offset(point(px(0.), px(0.)));
                cx.notify();
            }
        });
        let mut header = div().flex().flex_col().gap(px(5.))
            .child(div().text_color(colors.muted_foreground).child("仅当前目录 · 比较全部行列，不沿用筛选或隐藏设置 · 文件夹变化后请重新比较"))
            .child(div().flex().items_center().gap(px(6.))
                .child(format!("{}/{} · 差异或提示 {changed} · 单侧 {unmatched} · 失败 {errors}", batch.results.len(), batch.total))
                .child(div().flex_1())
                .child(Button::new("batch-issues").size(ButtonSize::Xs).variant(if issues_only { ButtonVariant::Default } else { ButtonVariant::Outline })
                    .label("只看差异和异常").on_click(toggle(!issues_only, use_keys))))
            .when(!batch.message.is_empty(), |el| el.child(div().id("batch-message").max_h(px(38.)).overflow_y_scroll().text_color(colors.info).child(batch.message.clone())))
            .children(self.export_feedback(theme, cx));
        if batch.total > 0 {
            let mode = if batch.options.keys.is_empty() { "自动对齐".to_owned() } else { format!("主键 {}", batch.options.keys.join(" + ")) };
            header = header.child(div().max_h(px(38.)).id("batch-config").overflow_y_scroll().child(format!("本批：{mode} · 容差 {}", batch.options.tolerance)));
            if batch.options.tolerance != self.prefs.numeric_tolerance {
                header = header.child("容差已更改，请重新比较或恢复原容差后查看。");
            }
        }
        let mut actions = div();
        if running {
            actions = actions.child(Button::new("batch-cancel").variant(ButtonVariant::Outline).size(ButtonSize::Xs).label("停止比较")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.batch.task = None;
                    this.batch.message = "已停止，仅显示已完成的结果".into();
                    cx.notify();
                })));
        } else {
            if !keys.is_empty() {
                actions = actions.child(Button::new("batch-keys").size(ButtonSize::Xs)
                    .variant(if use_keys { ButtonVariant::Default } else { ButtonVariant::Outline })
                    .label(if use_keys { "✓ 用当前主键" } else { "用当前主键" }).on_click(toggle(issues_only, !use_keys)));
            }
            actions = actions.child(Button::new("export-batch").size(ButtonSize::Xs).variant(ButtonVariant::Outline)
                .label("整批导出 Excel").aria_label("导出全部批量比较结果，不受搜索和分页影响")
                .disabled(!self.can_export(true))
                .on_click(cx.listener(|this, _, window, cx| this.export_excel(true, window, cx))));
            actions = actions.child(Button::new("batch-start").size(ButtonSize::Xs)
                .label(if batch.complete() { "重新比较" } else { "开始比较" })
                .disabled(self.tolerance_error.is_some() || self.comparison.running())
                .on_click(cx.listener(move |this, _, window, cx| this.start_batch(use_keys, window, cx))));
        }
        ComparisonPanel { title: "文件夹批量比较".into(), width: 940., header, rows, pages, actions }
            .render(popup, viewport, theme, cx)
    }
}

fn render_key_chooser(
    popup: &ColumnChooserPopup, keys: &[String], data: &DiffData,
    viewport: gpui_kit::Size<Pixels>, theme: &UiTheme, cx: &mut Context<App>,
) -> AnyElement {
    let colors = &theme.colors;
    let needle = popup.search.trim().to_lowercase();
    let matching: Vec<_> = data.columns.iter().filter(|c| c.left.is_some() && c.right.is_some())
        .filter(|c| needle.is_empty() || c.name.to_lowercase().contains(&needle)).collect();
    let pages = matching.len().div_ceil(MAX_FILTER_LIST_RENDERED);
    let start = popup.page.min(pages.saturating_sub(1)) * MAX_FILTER_LIST_RENDERED;
    let mut rows = Vec::new();
    for (i, col) in matching.iter().enumerate().skip(start).take(MAX_FILTER_LIST_RENDERED) {
        let upper = col.name.to_ascii_uppercase();
        let selected = keys.contains(&upper);
        let hidden = data.is_upper_hidden(&upper);
        let hover = colors.accent;
        rows.push(div().id(("key-option", i)).flex().items_center().flex_shrink_0().h(px(30.)).px(px(8.))
            .gap(px(8.)).cursor_pointer().rounded(theme.radius.sm)
            .when(selected, |el| el.bg(colors.info.opacity(0.10))).hover(move |s| s.bg(hover))
            .child(checkbox_box(selected, false, theme)).child(div().flex_1().child(col.name.clone()))
            .when(hidden, |el| el.child(div().text_color(colors.muted_foreground).child("已隐藏")))
            .on_click(cx.listener(move |this, _, _, cx| this.toggle_key(Some(&upper), cx))).into_any_element());
    }
    if rows.is_empty() {
        rows.push(div().text_color(colors.muted_foreground).child("没有匹配的共同列").into_any_element());
    }
    let invalid = keys.iter().any(|k| data.shared_column(k).is_none());
    let text = if keys.is_empty() { "自动对齐（未选主键）".to_owned() } else { keys.join(" + ") };
    let mut header = div().flex().flex_col().gap(px(4.))
        .child(div().text_color(colors.muted_foreground).child("可多选。原值精确匹配，区分缺失标记，不受数值精度或隐藏列影响。"))
        .child(div().text_color(colors.muted_foreground).child("重复键按出现顺序一一配对，多出的记录保留为单侧行。"))
        .child(div().id("key-summary").max_h(px(46.)).overflow_y_scroll().text_color(colors.info).child(text));
    if invalid {
        header = header.child(div().text_color(colors.destructive).child("部分键列已不存在，请清空后重新选择。"));
    } else if keys == data.keys && let Some(warning) = data.key_report.warning() {
        header = header.child(div().text_color(colors.destructive).child(warning));
        let [left, right] = data.key_report.first_repeat;
        if left.is_some() || right.is_some() {
            let label = |row: Option<usize>| row.map_or_else(|| "无".into(), |n| format!("第 {n} 行"));
            header = header.child(format!("首个重复记录：左 {} / 右 {}", label(left), label(right)));
        }
    }
    let actions = div()
        .child(Button::new("clear-keys").variant(ButtonVariant::Ghost).size(ButtonSize::Xs).label("清空主键")
            .disabled(keys.is_empty()).on_click(cx.listener(|this, _, _, cx| this.toggle_key(None, cx))))
        .child(Button::new("apply-keys").size(ButtonSize::Xs).label("应用").disabled(invalid)
            .on_click(cx.listener(|this, _, window, cx| this.apply_keys(window, cx))));
    ComparisonPanel { title: format!("主键对齐 · 已选 {} 列", keys.len()), width: 600., header, rows, pages, actions }
        .render(popup, viewport, theme, cx)
}

fn render_metadata(
    popup: &ColumnChooserPopup, report: &MetadataReport, viewport: gpui_kit::Size<Pixels>,
    theme: &UiTheme, palette: DiffPalette, cx: &mut Context<App>,
) -> AnyElement {
    let ChooserMode::Metadata { variables, differences } = popup.mode else { unreachable!() };
    let paired = report.present == [true, true];
    let colors = &theme.colors;
    let needle = popup.search.trim().to_lowercase();
    let switch = |variables, differences| cx.listener(move |this, _, _, cx| {
        if let Some(popup) = &mut this.column_chooser {
            popup.mode = ChooserMode::Metadata { variables, differences };
            popup.page = 0;
            popup.scroll_handle.set_offset(point(px(0.), px(0.)));
            cx.notify();
        }
    });
    let variant = |on| if on { ButtonVariant::Default } else { ButtonVariant::Outline };
    let label = |name: &str, count| if paired { format!("{name} · {count} 项差异") } else { name.to_owned() };
    let side = |index: usize, title: &'static str| {
        div().min_w_0().flex_1().child(if report.present[index] { title } else { "未打开" })
    };
    let header = div().flex().flex_col().gap(px(8.))
        .child(div().flex().items_center().gap(px(6.))
            .child(Button::new("metadata-dataset").size(ButtonSize::Xs).variant(variant(!variables))
                .label(label("数据集", report.changed_fields)).on_click(switch(false, differences)))
            .child(Button::new("metadata-variables").size(ButtonSize::Xs).variant(variant(variables))
                .label(if paired { format!("变量属性 · {} 个变量有差异", report.changed_variables) }
                    else { format!("变量属性 · {} 列", report.variables.len()) }).on_click(switch(true, differences)))
            .child(div().flex_1())
            .when(paired, |el| el.child(Button::new("metadata-differences").size(ButtonSize::Xs)
                .variant(variant(differences)).label(if differences { "✓ 只看差异" } else { "只看差异" })
                .on_click(switch(variables, !differences)))))
        .child(div().flex().items_center().gap(px(8.)).pl(px(8.)).pr(px(20.)).text_color(colors.muted_foreground)
            .child(div().w(px(144.)).child("属性")).child(side(0, "左侧")).child(side(1, "右侧")));
    let property_row = |p: &Property, present: [bool; 2]| {
        let changed = paired && (present != [true, true] || p.differs());
        let value = |index: usize| {
            let text = match (&p.values[index], present[index]) {
                (_, false) => "—".to_owned(),
                (None, true) => "未设置".to_owned(),
                (Some(s), true) if s.is_empty() => "（空）".to_owned(),
                (Some(s), true) => s.clone(),
            };
            let fg = if !present[index] || p.values[index].is_none() { colors.muted_foreground }
                else if !changed { colors.popover_foreground }
                else if index == 0 { palette.removed_fg } else { palette.added_fg };
            div().min_w_0().flex_1().text_color(fg).child(text)
        };
        div().flex().flex_shrink_0().gap(px(8.)).px(px(8.)).py(px(5.)).border_b_1().border_color(colors.border)
            .when(changed, |el| el.bg(palette.changed_row_bg))
            .child(div().w(px(144.)).flex_shrink_0().text_color(if changed { palette.changed_fg } else { colors.muted_foreground })
                .child(if changed { format!("≠ {}", p.label) } else { p.label.to_owned() }))
            .child(value(0)).child(value(1)).into_any_element()
    };
    let mut rows = Vec::new();
    let mut pages = 1;
    if variables {
        const PAGE_SIZE: usize = 20;
        let matched: Vec<_> = report.variables.iter()
            .filter(|v| !differences || v.differs())
            .filter(|v| needle.is_empty() || v.name.to_lowercase().contains(&needle) || v.fields.iter().any(|p| p.matches(&needle)))
            .collect();
        pages = matched.len().div_ceil(PAGE_SIZE);
        let start = popup.page.min(pages.saturating_sub(1)) * PAGE_SIZE;
        for variable in matched.into_iter().skip(start).take(PAGE_SIZE) {
            let (status, fg) = match variable.present {
                [true, false] if paired => ("仅左", palette.removed_fg),
                [false, true] if paired => ("仅右", palette.added_fg),
                _ if paired && variable.differs() => ("属性不同", palette.changed_fg),
                _ if paired => ("一致", colors.muted_foreground),
                _ => ("", colors.muted_foreground),
            };
            rows.push(div().flex().flex_shrink_0().justify_between().bg(colors.muted).px(px(8.)).py(px(6.))
                .child(div().font_weight(FontWeight::SEMIBOLD).child(variable.name.clone()))
                .child(div().text_color(fg).child(status)).into_any_element());
            for p in &variable.fields {
                if !differences || variable.present != [true, true] || p.differs() {
                    rows.push(property_row(p, variable.present));
                }
            }
        }
    } else {
        for p in &report.dataset {
            if (!differences || p.differs()) && (needle.is_empty() || p.matches(&needle)) {
                rows.push(property_row(p, report.present));
            }
        }
    }
    if rows.is_empty() {
        rows.push(div().p(px(12.)).text_color(colors.muted_foreground)
            .child(if differences && needle.is_empty() { "此页没有属性差异" } else { "没有匹配的属性" }).into_any_element());
    }
    let title = if paired { "SAS 元数据比较" } else { "SAS 元数据查看" };
    let actions = div().text_color(colors.muted_foreground).child("包含隐藏列，不计入单元格差异");
    ComparisonPanel { title: title.into(), width: 920., header, rows, pages, actions }
        .render(popup, viewport, theme, cx)
}

struct ColumnChooserSnapshot {
    total_cols: usize,
    visible_total: usize,
    hidden_total: usize,
    items: Vec<(String, String, bool, ColumnDiff, usize)>,
}

fn render_column_chooser_popup(
    popup: &ColumnChooserPopup,
    snapshot: ColumnChooserSnapshot,
    viewport: gpui_kit::Size<Pixels>,
    theme: &UiTheme,
    palette: DiffPalette,
    cx: &mut Context<App>,
) -> impl IntoElement + use<> {
    let colors = &theme.colors;
    let popup_w = 296.0_f32;
    let estimated_h = 360.0_f32;
    let vw = f32::from(viewport.width);
    let vh = f32::from(viewport.height);
    let left = (f32::from(popup.anchor.x) - popup_w + 24.0)
        .min((vw - popup_w - 8.0).max(8.0))
        .max(8.0);
    let top = (f32::from(popup.anchor.y) + 12.0)
        .min((vh - estimated_h - 8.0).max(40.0))
        .max(40.0);
    let hover_bg = colors.accent;

    let total_cols = snapshot.total_cols;
    let visible_total = snapshot.visible_total;
    let hidden_total = snapshot.hidden_total;

    let needle = popup.search.trim().to_lowercase();
    let matching: Vec<_> = snapshot
        .items
        .into_iter()
        .filter(|(name, _, _, _, _)| needle.is_empty() || name.to_lowercase().contains(&needle))
        .collect();
    let matching_total = matching.len();
    let matching_visible = matching.iter().filter(|(_, _, hidden, _, _)| !*hidden).count();
    let tri = if matching_total == 0 || matching_visible == 0 {
        Some(false)
    } else if matching_visible == matching_total {
        Some(true)
    } else {
        None
    };

    let mut list_items: Vec<AnyElement> = Vec::new();
    let list_h = if matching.is_empty() {
        list_items.push(
            div()
                .flex_shrink_0()
                .px(px(10.))
                .py(px(8.))
                .text_xs()
                .text_color(colors.muted_foreground)
                .child("没有匹配的列")
                .into_any_element(),
        );
        36.0
    } else {
        for (i, (name, upper, hidden, diff, changed_cells)) in
            matching.into_iter().take(MAX_FILTER_LIST_RENDERED).enumerate()
        {
            let visible = !hidden;
            let status_pill = if hidden {
                Some(diff_pill(
                    SharedString::from("已隐藏"),
                    colors.muted,
                    colors.muted_foreground,
                ))
            } else {
                match diff {
                    ColumnDiff::LeftOnly => Some(diff_pill(
                        SharedString::from("仅左"),
                        palette.removed_emphasis_bg,
                        palette.removed_fg,
                    )),
                    ColumnDiff::RightOnly => Some(diff_pill(
                        SharedString::from("仅右"),
                        palette.added_emphasis_bg,
                        palette.added_fg,
                    )),
                    ColumnDiff::Changed => Some(diff_pill(
                        SharedString::from(format!("~{changed_cells}")),
                        palette.changed_row_bg,
                        palette.changed_fg,
                    )),
                    ColumnDiff::Same => None,
                }
            };
            let upper_for_click = upper;
            let name_color = if hidden {
                colors.muted_foreground
            } else {
                colors.foreground
            };
            list_items.push(
                div()
                    .id(("col-chooser-item", i))
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .h(px(26.))
                    .mx(px(4.))
                    .px(px(6.))
                    .rounded(theme.radius.sm)
                    .cursor_pointer()
                    .text_xs()
                    .hover(move |s| s.bg(hover_bg))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.set_column_hidden(&upper_for_click, visible, cx);
                    }))
                    .child(checkbox_box(visible, false, theme))
                    .child(div().min_w_0().flex_1().truncate().text_color(name_color).child(name))
                    .when_some(status_pill, |el, pill| el.child(pill))
                    .into_any_element(),
            );
        }
        let has_overflow = matching_total > MAX_FILTER_LIST_RENDERED;
        if has_overflow {
            list_items.push(
                div()
                    .flex_shrink_0()
                    .px(px(10.))
                    .py(px(4.))
                    .text_xs()
                    .text_color(colors.muted_foreground)
                    .child(format!(
                        "已显示前 {MAX_FILTER_LIST_RENDERED} / {matching_total} 列，请用搜索缩小范围"
                    ))
                    .into_any_element(),
            );
        }
        let rendered_rows =
            matching_total.min(MAX_FILTER_LIST_RENDERED) + usize::from(has_overflow);
        ((rendered_rows as f32) * 26.0 + 8.0).min(230.0)
    };

    let list_area = div()
        .relative()
        .w_full()
        .h(px(list_h))
        .overflow_hidden()
        .child(
            div()
                .id("column-chooser-list")
                .size_full()
                .track_scroll(&popup.scroll_handle)
                .overflow_y_scroll()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .min_w_full()
                        .py(px(4.))
                        .pr(px(10.))
                        .children(list_items),
                ),
        )
        .child(
            scroll_area_scrollbar_for("column-chooser-scrollbar", &popup.scroll_handle, cx)
                .mode(ScrollbarMode::Always),
        );

    deferred(
        div()
            .id("column-chooser-backdrop")
            .absolute()
            .inset_0()
            .occlude()
            .on_scroll(|_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Left, cx.listener(|this, _, _, cx| {
                this.close_column_chooser(cx);
            }))
            .on_mouse_down(MouseButton::Right, cx.listener(|this, _, _, cx| {
                this.close_column_chooser(cx);
            }))
            .child(
                div()
                    .id("column-chooser-popup")
                    .absolute()
                    .left(px(left))
                    .top(px(top))
                    .w(px(popup_w))
                    .occlude()
                    .bg(colors.popover)
                    .text_color(colors.popover_foreground)
                    .border_1()
                    .border_color(colors.border)
                    .rounded(theme.radius.lg)
                    .shadow(theme.shadows.lg.to_vec())
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .py(px(8.))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.))
                            .px(px(10.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child("列管理"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(colors.muted_foreground)
                                            .child(format!("{visible_total}/{total_cols} 显示")),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(colors.muted_foreground)
                                    .child("隐藏列不比较值，主键仍参与对齐"),
                            ),
                    )
                    .child(
                        div()
                            .px(px(10.))
                            .child(
                                Input::new(&popup.search_input)
                                    .aria_label("搜索列名")
                                    .h(px(28.))
                                    .text_xs(),
                            ),
                    )
                    .child(
                        div()
                            .id("column-chooser-select-all")
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .h(px(26.))
                            .px(px(10.))
                            .border_t_1()
                            .border_b_1()
                            .border_color(colors.border)
                            .cursor_pointer()
                            .text_xs()
                            .hover(move |s| s.bg(hover_bg))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_all_chooser_columns(cx);
                            }))
                            .child(checkbox_box(tri == Some(true), tri.is_none(), theme))
                            .child(div().flex_1().child("全选"))
                            .child(
                                div()
                                    .text_color(colors.muted_foreground)
                                    .child(format!("{matching_visible}/{matching_total}")),
                            ),
                    )
                    .child(list_area)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .px(px(10.))
                            .pt(px(4.))
                            .border_t_1()
                            .border_color(colors.border)
                            .when(hidden_total > 0, |el| {
                                el.child(
                                    Button::new("col-chooser-show-all")
                                        .variant(ButtonVariant::Ghost)
                                        .size(ButtonSize::Xs)
                                        .label("全部显示")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.show_all_columns(cx);
                                        })),
                                )
                            })
                            .child(div().flex_1())
                            .child(
                                Button::new("col-chooser-close")
                                    .variant(ButtonVariant::Outline)
                                    .size(ButtonSize::Xs)
                                    .label("关闭")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.close_column_chooser(cx);
                                    })),
                            ),
                    ),
            ),
    )
    .with_priority(POPUP_PRIORITY)
}

fn render_cell_context_menu(
    menu: &CellContextMenu,
    viewport: gpui_kit::Size<Pixels>,
    theme: &UiTheme,
    cx: &mut Context<App>,
) -> impl IntoElement + use<> {
    let colors = &theme.colors;
    let menu_w = 216.0_f32;
    let item_count = 4
        + usize::from(menu.has_left)
        + usize::from(menu.has_right)
        + usize::from(menu.selected_cols > 0);
    let estimated_h = (item_count as f32) * 28.0 + 36.0;
    let vw = f32::from(viewport.width);
    let vh = f32::from(viewport.height);
    let left = f32::from(menu.anchor.x)
        .min((vw - menu_w - 8.0).max(8.0))
        .max(8.0);
    let top = f32::from(menu.anchor.y)
        .min((vh - estimated_h - 8.0).max(40.0))
        .max(40.0);
    let hover_bg = colors.accent;
    let muted = colors.muted_foreground;

    let menu_item = |id: &'static str,
                     label: SharedString,
                     shortcut: &'static str,
                     on_click: Box<dyn Fn(&ClickEvent, &mut Window, &mut GpuiApp)>| {
        div()
            .id(id)
            .flex()
            .items_center()
            .justify_between()
            .gap(px(12.))
            .h(px(28.))
            .mx(px(4.))
            .px(px(8.))
            .rounded(theme.radius.sm)
            .cursor_pointer()
            .text_xs()
            .hover(move |s| s.bg(hover_bg))
            .on_click(on_click)
            .child(label)
            .when(!shortcut.is_empty(), |el| {
                el.child(div().text_xs().text_color(muted).child(shortcut))
            })
    };

    let menu_pane = menu.pane;
    let default_copy_mode = menu_pane.default_copy_mode();
    let mut card = div()
        .id("cell-context-menu")
        .absolute()
        .left(px(left))
        .top(px(top))
        .w(px(menu_w))
        .occlude()
        .bg(colors.popover)
        .text_color(colors.popover_foreground)
        .border_1()
        .border_color(colors.border)
        .rounded(theme.radius.lg)
        .shadow(theme.shadows.lg.to_vec())
        .flex()
        .flex_col()
        .py(px(4.))
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
        .child(
            div()
                .px(px(12.))
                .py(px(4.))
                .text_xs()
                .text_color(muted)
                .border_b_1()
                .border_color(colors.border)
                .mb(px(2.))
                .child(format!("已选 {} 个单元格", menu.count)),
        )
        .child(menu_item(
            "ctx-copy",
            "复制".into(),
            "Ctrl+C",
            Box::new(cx.listener(move |this, _, window, cx| {
                this.copy_selection(default_copy_mode, false, window, cx);
            })),
        ))
        .child(menu_item(
            "ctx-copy-headers",
            "带表头复制".into(),
            "Ctrl+Shift+C",
            Box::new(cx.listener(move |this, _, window, cx| {
                this.copy_selection(default_copy_mode, true, window, cx);
            })),
        ));

    if menu.has_left {
        card = card.child(menu_item(
            "ctx-copy-left",
            "仅复制左侧值".into(),
            "",
            Box::new(cx.listener(|this, _, window, cx| {
                this.copy_selection(CopyMode::LeftOnly, false, window, cx);
            })),
        ));
    }
    if menu.has_right {
        card = card.child(menu_item(
            "ctx-copy-right",
            "仅复制右侧值".into(),
            "",
            Box::new(cx.listener(|this, _, window, cx| {
                this.copy_selection(CopyMode::RightOnly, false, window, cx);
            })),
        ));
    }

    if menu.selected_cols > 0 {
        let hide_label: SharedString = if menu.selected_cols == 1 {
            "隐藏当前列（不参与 Diff）".into()
        } else {
            format!("隐藏选中的 {} 列（不参与 Diff）", menu.selected_cols).into()
        };
        card = card
            .child(div().h(px(1.)).my(px(2.)).bg(colors.border))
            .child(menu_item(
                "ctx-hide-cols",
                hide_label,
                "",
                Box::new(cx.listener(|this, _, _, cx| {
                    this.hide_selected_columns(cx);
                })),
            ));
    }

    card = card
        .child(div().h(px(1.)).my(px(2.)).bg(colors.border))
        .child(menu_item(
            "ctx-select-all",
            "全选".into(),
            "Ctrl+A",
            Box::new(cx.listener(|this, _, window, cx| {
                this.select_all_cells(window, cx);
            })),
        ))
        .child(menu_item(
            "ctx-clear-selection",
            "清除选择".into(),
            "Esc",
            Box::new(cx.listener(|this, _, _, cx| {
                this.clear_cell_selection(cx);
            })),
        ));

    deferred(
        div()
            .id("cell-menu-backdrop")
            .absolute()
            .inset_0()
            .occlude()
            .on_scroll(|_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Left, cx.listener(|this, _, _, cx| {
                this.close_cell_menu(cx);
            }))
            .on_mouse_down(MouseButton::Right, cx.listener(|this, _, _, cx| {
                this.close_cell_menu(cx);
            }))
            .child(card),
    )
    .with_priority(POPUP_PRIORITY)
}

fn diff_summary_bar(
    data: &DiffData,
    sides: (bool, bool),
    filter_info: (usize, usize),
    selection_info: (usize, Option<String>),
    palette: DiffPalette,
    colors: &gpuicn::UiColors,
    clear_filters: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
    show_all_cols: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
    copy_selected: impl Fn(&ClickEvent, &mut Window, &mut GpuiApp) + 'static,
) -> impl IntoElement {
    let muted = colors.muted_foreground;
    let (active_filters, visible_rows) = filter_info;
    let (selected_count, copy_feedback) = selection_info;
    let visible_cols = data.visible_column_count();
    let hidden_cols = data.hidden_column_count();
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
    if !data.keys.is_empty() {
        if let Some(warning) = data.key_report.warning() {
            bar = bar.child(div().text_xs().text_color(colors.destructive).child(warning));
        }
        if data.key_report.unavailable.is_empty() {
            bar = bar.child(div().text_xs().text_color(colors.info).child(format!("主键：{}", data.keys.join(" + "))));
        }
    }
    if let Some(label) = data.agreement_label() {
        bar = bar
            .child(diff_pill(format!("✓ {label}"), palette.added_bg, palette.added_fg))
            .child(div().text_color(muted).child(format!("共 {} 行 · {} 列", data.rows(), visible_cols)));
    } else {
        if !data.has_visible_shared_columns() {
            let reason = if visible_cols == 0 { "无可见列" } else { "无可见共同列" };
            bar = bar.child(diff_pill(format!("{reason}，未比较值"), colors.muted, muted));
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
        bar = bar.child(div().text_xs().text_color(muted).child(format!("列({visible_cols})")));
        if data.left_only_cols > 0 {
            bar = bar.child(diff_pill(format!("-{} 仅左列", data.left_only_cols), palette.removed_bg, palette.removed_fg));
        }
        if data.right_only_cols > 0 {
            bar = bar.child(diff_pill(format!("+{} 仅右列", data.right_only_cols), palette.added_bg, palette.added_fg));
        }
        if data.changed_cols > 0 {
            bar = bar.child(diff_pill(format!("~{} 变更列", data.changed_cols), palette.changed_bg, palette.changed_fg));
        }
    }
    if data.properties.has_changes() {
        bar = bar.child(diff_pill(format!("属性差异：{} 个变量 · 数据集 {} 项",
            data.properties.changed_variables, data.properties.changed_fields), palette.changed_bg, palette.changed_fg));
    }
    if hidden_cols > 0 {
        bar = bar
            .child(diff_pill(
                format!("已隐藏 {hidden_cols} 列"),
                colors.muted,
                colors.muted_foreground,
            ))
            .child(
                Button::new("show-all-columns")
                    .variant(ButtonVariant::Ghost)
                    .size(ButtonSize::Xs)
                    .label("显示全部列")
                    .on_click(show_all_cols),
            );
    }
    if active_filters > 0 {
        bar = bar
            .child(diff_pill(
                format!("筛选 {}/{} 行（{} 列）", visible_rows, data.rows(), active_filters),
                colors.info.opacity(0.14),
                colors.info,
            ))
            .child(
                Button::new("clear-all-filters")
                    .variant(ButtonVariant::Ghost)
                    .size(ButtonSize::Xs)
                    .label("清除筛选")
                    .on_click(clear_filters),
            );
    }
    if selected_count > 0 {
        bar = bar
            .child(diff_pill(
                format!("已选 {selected_count} 格"),
                colors.info.opacity(0.14),
                colors.info,
            ))
            .child(
                Button::new("copy-selected-cells")
                    .variant(ButtonVariant::Outline)
                    .size(ButtonSize::Xs)
                    .label("复制")
                    .on_click(copy_selected),
            );
    }
    if let Some(msg) = copy_feedback {
        bar = bar.child(diff_pill(format!("✓ {msg}"), palette.added_bg, palette.added_fg));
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
        .child("按变量名对齐列，按主键或行内容对齐记录 · [不存在] ≠ SAS 缺失值 · 拖拽 / Shift / Ctrl 多选，Ctrl+C 复制")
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
    compact: bool,
    card_bg: Rgba,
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
    } else { "搜索或选择 SAS7BDAT 文件" };
    let (badge, badge_bg, badge_fg, accent_bar, clear_id) = if is_left {
        ("-", palette.removed_bg, palette.removed_fg, palette.removed_bar, "clear-left")
    } else {
        ("+", palette.added_bg, palette.added_fg, palette.added_bar, "clear-right")
    };
    div().flex_1().min_w_0().flex().overflow_hidden()
        .rounded(px(8.)).bg(card_bg).border_1().border_color(border)
        .child(div().w(px(3.)).flex_shrink_0().bg(accent_bar))
        .child(
            div().flex_1().min_w_0().flex().flex_col().gap(px(8.)).p(px(12.))
                .when(compact, |el| el.gap(px(2.)).p(px(4.)))
                .child(div().flex().items_center().justify_between().gap(px(8.))
                    .child(div().flex().items_center().gap(px(6.))
                        .child(diff_pill(badge, badge_bg, badge_fg))
                        .child(div().font_weight(FontWeight::SEMIBOLD).child(title)))
                    .child(div().flex().items_center().gap(px(6.))
                        .when(side.dir.is_some(), |row| {
                            row.child(Button::new(clear_id).variant(ButtonVariant::Ghost)
                                .size(ButtonSize::Xs).disabled(choosing_folder)
                                .label(if has_selection { "清空" } else { "忘记目录" }).on_click(clear))
                        })
                        .child(Button::new(title).variant(ButtonVariant::Default).disabled(choosing_folder)
                            .label("选择文件夹…").on_click(browse))))
                .child(div().text_sm().truncate().child(path))
                .child(combobox(&side.select).w_full().aria_label(title)
                    .placeholder(placeholder).disabled(side.files.is_empty())),
        )
}

fn value_detail(
    id: &'static str,
    label: &'static str,
    side: DetailSide,
    is_left: bool,
    diff: CellDiff,
    hex_mode: bool,
    compact: bool,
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

    let mut box_el = div()
        .id(id)
        .flex_1()
        .min_w_0()
        .h(px(if compact { 58. } else if hex_mode { 104. } else { 80. }))
        .p(px(if compact { 4. } else { 8. }))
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
        .child(div().text_xs().text_color(colors.muted_foreground).child(side.type_label))
        .when_some(side.meta_hint, |el, hint| {
            el.child(div().text_xs().text_color(colors.muted_foreground).truncate().child(hint))
        });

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
            let has_tags = segments.iter().any(|seg| {
                matches!(
                    seg,
                    DetailSegment::InvisibleTag { .. }
                        | DetailSegment::MissingTag { .. }
                        | DetailSegment::CharHex { .. }
                )
            });

            let render_tag = |tag_text: String, changed: bool| {
                let (tag_bg, tag_border, tag_fg, tag_weight) = if changed {
                    (char_bg, bar, emphasis_fg, FontWeight::BOLD)
                } else if is_one_sided_present {
                    (emphasis_bg, bar, emphasis_fg, FontWeight::BOLD)
                } else {
                    (colors.muted, colors.border, colors.muted_foreground, FontWeight::MEDIUM)
                };
                div()
                    .flex_shrink_0()
                    .rounded(px(999.))
                    .border_1()
                    .border_color(tag_border)
                    .bg(tag_bg)
                    .px(px(6.))
                    .py(px(1.))
                    .mx(px(1.))
                    .text_xs()
                    .font_weight(tag_weight)
                    .text_color(tag_fg)
                    .child(tag_text)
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

            if segments.is_empty() {
                div()
                    .font_family(mono_font)
                    .text_color(colors.muted_foreground)
                    .child("(空白)")
                    .into_any_element()
            } else if !has_tags {
                let mut container = div()
                    .w_full()
                    .font_family(mono_font)
                    .whitespace_normal()
                    .text_color(base_fg);
                if let Some(DetailSegment::Text { text, changed_ranges }) =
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
                        DetailSegment::MissingTag { label, changed } => {
                            flow = flow.child(render_tag(label, changed));
                        }
                        DetailSegment::CharHex { display, hex, changed } => {
                            let mut group = div()
                                .flex_shrink_0()
                                .flex()
                                .items_center()
                                .gap(px(2.))
                                .mr(px(4.));
                            if let Some(ch_text) = display {
                                let is_space = ch_text == "␣";
                                let mut ch_el = div().child(ch_text);
                                if changed {
                                    ch_el = ch_el
                                        .rounded(px(3.))
                                        .px(px(2.))
                                        .bg(char_bg)
                                        .text_color(emphasis_fg)
                                        .font_weight(FontWeight::BOLD);
                                } else if is_space {
                                    ch_el = ch_el.text_color(colors.muted_foreground);
                                }
                                group = group.child(ch_el);
                            }
                            flow = flow.child(group.child(render_tag(hex, changed)));
                        }
                    }
                }
                flow.into_any_element()
            }
        }
    };

    box_el.child(header).child(body)
}

fn app_logo() -> std::sync::Arc<gpui_kit::Image> {
    std::sync::Arc::new(gpui_kit::Image::from_bytes(
        gpui_kit::ImageFormat::Png,
        include_bytes!("../assets/logo.png").to_vec(),
    ))
}

fn soft_dark_theme() -> UiTheme {
    let mut theme = UiTheme::neutral_dark();
    let c = &mut theme.colors;
    let fg = rgb(0xe6e8ec);
    let dark_ink = rgb(0x1b1d22);
    c.background = rgb(0x1e2024);
    c.foreground = fg;
    c.card = rgb(0x24272c);
    c.card_foreground = fg;
    c.popover = rgb(0x2b2f37);
    c.popover_foreground = fg;
    c.primary = rgb(0xdce1ea);
    c.primary_foreground = dark_ink;
    c.secondary = rgb(0x313640);
    c.secondary_foreground = fg;
    c.muted = rgb(0x272b32);
    c.muted_foreground = rgb(0x9aa2b1);
    c.accent = rgb(0x323741);
    c.accent_foreground = fg;
    c.destructive_foreground = fg;
    c.success_foreground = dark_ink;
    c.warning_foreground = dark_ink;
    c.info_foreground = dark_ink;
    c.border = rgb(0x343942);
    c.input = rgb(0x3e4450);
    c.ring = rgb(0x6b778c);
    c.sidebar = rgb(0x191b1f);
    c.sidebar_foreground = fg;
    c.sidebar_accent = rgb(0x2c3038);
    c.sidebar_accent_foreground = fg;
    c.sidebar_border = rgb(0x30353e);
    c.sidebar_ring = rgb(0x6b778c);
    c.overlay = Rgba {
        r: 0.06,
        g: 0.07,
        b: 0.09,
        a: 0.55,
    };
    theme
}

fn main() {
    cleanup_old_binary();
    let (prefs, settings) = SettingsStore::load(SettingsFile::local_path());
    run(
        AppConfig::new("SAS 数据集对比")
            .appearance(prefs.appearance)
            .themes(UiTheme::neutral_light(), soft_dark_theme())
            .window_options(WindowOptions {
                window_min_size: Some(size(px(660.), px(500.))),
                ..title_bar_window_options()
            }),
        move |window, cx| App::new(window, cx, prefs, settings),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dataset<const N: usize>(columns: [(&str, Vec<Cell>); N]) -> Dataset {
        let rows = columns.first().map_or(0, |(_, cells)| cells.len());
        let (names, columns): (Vec<_>, Vec<_>) = columns.into_iter().map(|(name, cells)| {
            assert_eq!(cells.len(), rows);
            (name.to_owned(), cells)
        }).unzip();
        let formats = vec![None; names.len()];
        Dataset { names, formats, columns, rows, ..Dataset::default() }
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

    fn test_grid(data: DiffData) -> GridCore {
        GridCore::new(data, HashMap::new(), false)
    }

    fn numbers(values: &[f64]) -> Vec<Cell> {
        values.iter().copied().map(Cell::Number).collect()
    }

    fn keyed(left: Dataset, right: Dataset, keys: &[&str]) -> DiffData {
        DiffData::build_configured(left, right, 0., HashSet::new(), keys.iter().map(|k| k.to_ascii_uppercase()).collect())
    }

    #[test]
    fn key_alignment_retains_source_rows_across_reordering_and_inserts() {
        let left = dataset([("ID", numbers(&[1., 2., 3.])), ("VAL", numbers(&[10., 20., 30.]))]);
        let right = dataset([("VAL", numbers(&[31., 40., 10.])), ("id", numbers(&[3., 4., 1.]))]);
        let diff = keyed(left, right, &["id"]);
        assert_eq!((diff.changed_rows, diff.left_only_rows, diff.right_only_rows), (1, 1, 1));
        assert_eq!((diff.changed_cells, diff.diff_count), (1, 5));
        assert_eq!(diff.aligned_rows[0], AlignedRow { left: Some(0), right: Some(2), diff: RowDiff::Same });
        assert_eq!(diff.row_gutter_label(2), "3/1");
        assert_eq!(diff.row_side_gutter_label(3, GridPane::SplitRight).as_deref(), Some("2"));
        assert_eq!(diff.key_report.warning(), None);
    }

    #[test]
    fn key_alignment_reports_duplicates_and_pairs_each_occurrence_once() {
        let left = dataset([("K", numbers(&[1., 2., 1., 1., 3.])), ("N", numbers(&[1., 1., 2., 3., 1.]))]);
        let right = dataset([("K", numbers(&[2., 1., 2., 1., 4., 4.])), ("N", numbers(&[1., 2., 2., 1., 1., 2.]))]);
        let mut diff = keyed(left, right, &["K"]);
        assert_eq!(diff.key_report.duplicate_groups, [1, 3]);
        assert_eq!(diff.key_report.first_repeat, [Some(3), Some(3)]);
        assert_eq!(diff.aligned_rows.iter().map(|r| r.right).collect::<Vec<_>>(),
            [Some(1), Some(0), Some(3), None, None, Some(2), Some(4), Some(5)]);
        assert_eq!((diff.changed_rows, diff.left_only_rows, diff.right_only_rows), (2, 2, 3));
        diff.configure(HashSet::new(), vec!["K".into(), "N".into()]);
        assert_eq!(diff.key_report.warning(), None);
        assert_eq!(diff.changed_rows, 0);
        assert_eq!(diff.row_gutter_label(0), "1/4");
        assert_eq!(diff.row_gutter_label(2), "3/2");
    }

    #[test]
    fn key_alignment_uses_exact_typed_components_and_distinct_missing_tags() {
        let text = |s: &str| Cell::Text(s.into());
        let mut left = dataset([
            ("A", vec![text("a|b"), text("a"), text("1"), Cell::Missing(Some('A')), Cell::Missing(None),
                Cell::Number(-0.), Cell::Number(1.01), text(""), Cell::Bytes(b"1".to_vec().into())]),
            ("B", vec![text("c"), text("b|c"), text(""), text("z"), text("z"), text("z"), text("z"), text("."), text("z")]),
        ]);
        let mut right = dataset([
            ("b", vec![text("b|c"), text("c"), text(""), text("z"), text("z"), text("z"), text("z"), text("."), text("z")]),
            ("a", vec![text("a"), text("a|b"), Cell::Number(1.), Cell::Missing(None), Cell::Missing(Some('A')),
                Cell::Number(0.), Cell::Number(1.02), text(""), text("1")]),
        ]);
        left.formats[0] = SasFormat::from_parts(None, 5, 1);
        right.formats[1] = left.formats[0].clone();
        let mut diff = keyed(left, right, &["A", "B"]);
        diff.set_tolerance(1.);
        assert_eq!(diff.key_report.duplicate_groups, [0, 0]);
        assert_eq!(diff.key_report.missing_rows, [4, 4]);
        assert_eq!(diff.aligned_rows.iter().map(|r| r.right).collect::<Vec<_>>(),
            [Some(1), Some(0), None, Some(4), Some(3), Some(5), None, Some(7), None, Some(2), Some(6), Some(8)]);
    }

    #[test]
    fn key_alignment_latest_request_wins_during_repeated_edits_and_refresh() {
        let mut state = CompareState::default();
        let installed = Vec::new();
        let first = state.begin(Some(vec!["ID".into()]), &installed);
        assert_eq!(state.keys(&installed), ["ID"]);
        let clear = state.begin(Some(Vec::new()), &installed);
        assert!(!state.reading_files);
        assert!(!state.finish(first));
        assert!(state.running() && state.keys(&installed).is_empty());
        assert!(state.finish(clear));
        assert!(!state.running());

        let old = state.begin(Some(vec!["ID".into()]), &installed);
        let edit = state.begin(Some(vec!["GROUP".into()]), &installed);
        let refresh = state.begin(None, &installed);
        assert!(state.reading_files);
        assert_eq!(state.keys(&installed), ["GROUP"]);
        let latest = state.begin(Some(vec!["ID".into(), "GROUP".into()]), &installed);
        assert!(state.reading_files);
        assert!(!state.finish(refresh));
        assert!(!state.finish(old));
        assert_eq!(state.keys(&installed), ["ID", "GROUP"]);
        assert!(state.finish(latest));
        assert!(!state.finish(edit));
        assert!(!state.running());
    }

    #[test]
    fn key_alignment_survives_hidden_keys_filters_and_refresh_edits() {
        let make = || dataset([("ID", numbers(&[1., 2.])), ("N", numbers(&[10., 20.]))]);
        let other = || dataset([("ID", numbers(&[2., 1.])), ("N", numbers(&[20., 10.01]))]);
        let mut grid = test_grid(DiffData::build(make(), other()));
        let original = grid.view_options();
        let prepared = test_grid(keyed(make(), other(), &["ID"]));
        grid.toggle_only_diffs();
        grid.set_column_hidden("ID", true);
        grid.selection.select_single(0, 0);
        grid.install_refresh(prepared, &original);
        assert_eq!(grid.data.keys, ["ID"]);
        assert!(grid.focus_position().is_none());
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), [0]);
        assert_eq!(grid.differences.len, 1);
        assert_eq!(grid.search_snapshot().search("10.01", || false).unwrap().lookup(0).1, (false, true));
        grid.navigate(Navigation::Difference, false, GridPane::SplitRight);
        assert_eq!(grid.copy_selected_text(CopyMode::RightOnly, false), Some(("10.01".into(), 1)));
        grid.set_tolerance(0.1);
        assert!(grid.visible_rows.is_empty());
        assert_eq!(grid.data.aligned_rows[0].right, Some(1));
        grid.apply_filter(FilterKey::Column("N".into()), HashSet::new(), 2, false);
        grid.set_tolerance(0.);
        assert!(grid.visible_rows.is_empty());
        grid.clear_all_filters();
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), [0]);
        grid.install_refresh(test_grid(DiffData::build(make(), other())), &original);
        assert_eq!(grid.data.keys, ["ID"]);
        assert_eq!(grid.data.changed_rows, 1);
    }

    #[test]
    fn key_alignment_does_not_silently_shorten_or_lose_a_composite_key() {
        let make = || dataset([("ID", numbers(&[1., 1.])), ("N", numbers(&[1., 2.]))]);
        let mut grid = test_grid(keyed(make(), make(), &["ID", "N"]));
        grid.replace_data(DiffData::build(make(), dataset([("ID", numbers(&[1., 1.]))])));
        assert_eq!(grid.data.key_report.unavailable, ["N"]);
        assert!(grid.data.key_report.warning().unwrap().contains("自动对齐"));
        assert_eq!(grid.data.key_report.duplicate_groups, [0, 0]);
        grid.replace_data(DiffData::build(make(), make()));
        assert_eq!(grid.data.keys, ["ID", "N"]);
        assert_eq!(grid.data.key_report.warning(), None);
        let empty = dataset([("ID", Vec::new()), ("N", Vec::new())]);
        grid.replace_data(DiffData::build(empty, make()));
        assert_eq!(grid.data.right_only_rows, 2);
        let original = grid.view_options();
        grid.install_refresh(test_grid(DiffData::build(make(), make())), &original);
        assert!(grid.data.keys.is_empty());
    }

    fn with_metadata(mut data: Dataset) -> Dataset {
        data.metadata = Some(DatasetMetadata {
            table_name: Some("VS".into()), file_label: Some("生命体征".into()), encoding: Some("UTF-8".into()),
            row_count: data.rows as u64, ..DatasetMetadata::default()
        });
        data.variables = data.names.iter().enumerate().map(|(index, name)| ColumnMeta {
            index, name: name.clone(), logical_type: LogicalType::Float, physical_width: 8,
            offset: (index * 8) as u32, label: None, format: None, format_width: 0, format_digits: 0,
        }).collect();
        data
    }

    #[test]
    fn metadata_comparison_does_not_change_cell_counts_or_depend_on_visibility() {
        let make = || with_metadata(dataset([("ID", numbers(&[1.])), ("X", numbers(&[2.]))]));
        let left = make();
        let mut right = make();
        let header = right.metadata.as_mut().unwrap();
        header.file_label = Some("测量".into());
        header.encoding = Some("GBK".into());
        header.compression = sas7bdat::CompressionKind::Row;
        header.row_count = 2;
        header.deleted_row_count = 1;
        let x = &mut right.variables[1];
        x.label = Some("收缩压".into());
        x.logical_type = LogicalType::String;
        x.physical_width = 25;
        x.format = Some("$MYFMT".into());
        x.format_width = 20;
        let mut grid = test_grid(DiffData::build(left, right));
        assert_eq!(grid.data.agreement_label(), Some("数据值一致"));
        let report = grid.data.properties.clone();
        assert_eq!((report.changed_fields, report.changed_variables), (5, 1));
        assert_eq!(grid.data.diff_count, 0);
        assert!(report.dataset.iter().find(|p| p.label == "实际读取行数").is_some_and(|p| !p.differs()));
        let fields = &report.variables[1].fields;
        assert!(fields.iter().any(|p| p.matches("$myfmt20.")));
        assert!(fields.iter().any(|p| p.matches("收缩压")));
        assert!(fields.iter().any(|p| p.label == "类型" && p.differs()));
        grid.set_column_hidden("X", true);
        grid.toggle_only_diffs();
        assert!(grid.visible_rows.is_empty());
        assert_eq!(grid.differences.len, 0);
        assert!(Arc::ptr_eq(&grid.data.properties, &report));
        grid.replace_data(DiffData::build(make(), make()));
        assert!(!grid.data.properties.has_changes());
    }

    #[test]
    fn metadata_preserves_raw_numeric_formats_and_distinguishes_sas_storage_types() {
        let make = || with_metadata(dataset([("N", numbers(&[1.])), ("D", numbers(&[2.]))]));
        let mut left = make();
        let mut right = make();
        left.variables[0].format_width = 8;
        left.variables[0].format_digits = 2;
        right.variables[0].format_width = 8;
        right.variables[0].format_digits = 3;
        right.variables[1].logical_type = LogicalType::Date;
        right.variables[1].format = Some("DATE".into());
        let diff = DiffData::build(left, right);
        let report = &diff.properties;
        assert_eq!(report.changed_variables, 2);
        let fmt = report.variables[0].fields.iter().find(|f| f.label == "格式").unwrap();
        assert_eq!(fmt.values, [Some("8.2".into()), Some("8.3".into())]);
        assert!(report.variables[1].fields.iter().any(|p| p.label == "类型" && !p.differs()));
        assert!(report.variables[1].fields.iter().any(|p| p.matches("date.")));
        let mut right = make();
        right.columns[0][0] = Cell::Number(9.);
        let diff = DiffData::build(make(), right);
        assert_eq!(diff.diff_count, 1);
        assert!(!diff.properties.has_changes());
    }

    #[test]
    fn metadata_tracks_reordered_and_one_sided_variables_in_empty_files() {
        let left = with_metadata(dataset([("ID", vec![]), ("V", vec![]), ("X", vec![])]));
        let right = with_metadata(dataset([("V", vec![]), ("id", vec![]), ("Y", vec![])]));
        let diff = DiffData::build(left, right);
        let report = &diff.properties;
        assert_eq!(report.variables.len(), 4);
        assert_eq!(report.changed_variables, 4);
        let id = &report.variables[0];
        assert_eq!(id.present, [true, true]);
        assert!(id.fields.iter().any(|p| p.label == "位置" && p.differs()));
        assert!(id.fields.iter().any(|p| p.label == "变量名" && p.differs()));
        assert_eq!(report.variables[2].present, [true, false]);
        assert_eq!(report.variables[3].present, [false, true]);
        assert_eq!(diff.diff_count, 0);
        let single = DiffData::build(Dataset::default(), with_metadata(dataset([("ID", vec![])])));
        assert!(!single.properties.has_changes());
        assert_eq!(single.properties.present, [false, true]);
        assert_eq!(single.properties.variables[0].present, [false, true]);
        assert!(single.properties.dataset.iter().any(|p| p.matches("生命体征")));
    }

    #[test]
    fn metadata_times_distinguish_subsecond_changes_and_missing_timestamps() {
        let epoch = SystemTime::UNIX_EPOCH;
        assert_eq!(metadata_time(epoch), "1970-01-01T00:00:00Z");
        assert_eq!(metadata_time(epoch - Duration::from_millis(125)), "1969-12-31T23:59:59.875000000Z");
        let mut left = with_metadata(Dataset::default());
        let mut right = with_metadata(Dataset::default());
        left.metadata.as_mut().unwrap().modified_at = Some(epoch);
        right.metadata.as_mut().unwrap().modified_at = Some(epoch + Duration::from_micros(1));
        right.metadata.as_mut().unwrap().created_at = Some(epoch);
        let diff = DiffData::build(left, right);
        assert_eq!(diff.properties.changed_fields, 2);
        assert_eq!(diff.properties.changed_variables, 0);
    }

    #[test]
    fn sparse_hits_rank_and_wrap_across_empty_blocks() {
        let mut hits = CellHits::default();
        hits.push(1, (false, false));
        assert_eq!(hits.neighbor(None, false), None);
        assert_eq!(hits.ordinal(None), 0);
        let expected = [
            (2, (true, false)), (63, (true, true)), (64, (false, true)),
            (127, (true, false)), (258, (false, true)),
        ];
        for (pos, sides) in expected {
            hits.push(pos, sides);
        }
        assert_eq!(hits.len, expected.len());
        assert_eq!(hits.neighbor(None, false), expected.first().copied());
        assert_eq!(hits.neighbor(None, true), expected.last().copied());
        for pos in 0..=260 {
            let current = expected.iter().position(|&(p, _)| p == pos);
            let next = expected.iter().find(|&&(p, _)| p > pos).or(expected.first());
            let prev = expected.iter().rev().find(|&&(p, _)| p < pos).or(expected.last());
            assert_eq!(hits.ordinal(Some(pos)), current.map_or(0, |i| i + 1));
            assert_eq!(hits.neighbor(Some(pos), false), next.copied());
            assert_eq!(hits.neighbor(Some(pos), true), prev.copied());
        }
    }

    #[test]
    fn large_identity_and_uniform_hits_do_not_materialize_rows_or_cells() {
        let rows = ViewRows::All(1_000_000);
        assert_eq!(rows.get(999_999), Some(999_999));
        assert_eq!(rows.get(1_000_000), None);
        assert_eq!(rows.iter().nth(800_000), Some(800_000));
        let len = rows.len() * 1_000;
        for sides in [(true, false), (false, true), (true, true)] {
            let hits = CellHits::full(len, sides);
            assert!(hits.blocks.is_empty());
            assert_eq!(hits.ordinal(Some(len - 1)), len);
            assert_eq!(hits.lookup(len + 1), (len, (false, false)));
            assert_eq!(hits.neighbor(Some(0), true), Some((len - 1, sides)));
            assert_eq!(hits.neighbor(Some(len - 1), false), Some((0, sides)));
        }
        let mut grid = test_grid(DiffData::build(
            dataset([("N", numbers(&[1., 2., 3.]))]), dataset([("N", numbers(&[4., 5., 6.]))]),
        ));
        assert!(matches!(*grid.visible_rows, ViewRows::All(3)));
        assert_eq!(grid.differences.uniform, Some((true, true)));
        let snapshot = grid.search_snapshot();
        grid.apply_filter(FilterKey::Column("N".into()), HashSet::new(), 3, false);
        assert!(grid.visible_rows.is_empty());
        assert_eq!(snapshot.search("6", || false).unwrap().neighbor(None, false), Some((2, (false, true))));
    }

    #[test]
    fn selection_counts_overlap_and_reselected_holes_without_expanding_rows() {
        let mut sel = CellSelection::default();
        sel.committed_rects.push(CellRect::from_corners((0, 0), (999_999, 499)));
        sel.committed_rects.push(CellRect::from_corners((500_000, 250), (999_999, 749)));
        sel.excluded.extend([(0, 0), (500_000, 256), (0, 999)]);
        sel.active_rect = Some(CellRect::from_corners((500_000, 256), (999_999, 999)));
        assert_eq!(sel.selected_count(1_000_000, 1000), 749_999_999);
        assert_eq!(sel.selected_columns(1_000_000, 1000).len(), 1000);
        sel.committed_rects = vec![CellRect::from_corners((0, 0), (3, 3)),
            CellRect::from_corners((1, 1), (5, 4)), CellRect::single(6, 6)];
        sel.excluded = HashSet::from([(0, 0), (1, 2), (4, 4), (6, 6), (0, 5)]);
        for active in [None, Some(CellRect::from_corners((1, 2), (2, 5)))] {
            sel.active_rect = active;
            for rows in 0..9 {
                for cols in 0..9 {
                    let count = (0..rows).map(|r| (0..cols).filter(|&c| sel.is_selected(r, c)).count()).sum::<usize>();
                    let selected: Vec<_> = (0..cols).filter(|&c| (0..rows).any(|r| sel.is_selected(r, c))).collect();
                    assert_eq!(sel.selected_count(rows, cols), count);
                    assert_eq!(sel.selected_indices(rows, cols).1, selected);
                }
            }
        }
    }

    #[test]
    fn exact_ids_preserve_duplicates_and_never_pair_unmatched_right_rows() {
        let left = dataset([("A", numbers(&[0., 1., 1., 2.])), ("B", numbers(&[9., 4., 4., 3.]))]);
        let right = dataset([("B", numbers(&[4., 9., 3., 3.])), ("A", numbers(&[1., -0., 4., 8.]))]);
        let (l, r) = assign_canonical_row_ids(&left, &right, &[(0, 1), (1, 0)], 0..4, 0..4);
        assert_eq!(l[1], l[2]);
        assert_eq!(r, [l[1], l[0], u32::MAX, u32::MAX]);
        assert!(!l.contains(&u32::MAX));
    }

    #[test]
    fn single_dataset_hits_stop_at_the_last_cell() {
        for len in [0, 1, 63, 64, 65, 128, 129] {
            for left in [false, true] {
                let data = dataset([("X", (0..len).map(|_| Cell::Missing(None)).collect())]);
                let empty = Dataset::default();
                let mut grid = test_grid(if left {
                    DiffData::build(data, empty)
                } else {
                    DiffData::build(empty, data)
                });
                let rows = grid.visible_rows.clone();
                grid.toggle_only_diffs();
                assert!(Arc::ptr_eq(&rows, &grid.visible_rows));
                assert_eq!(grid.differences.len, len);
                assert_eq!(grid.differences.lookup(len), (len, (false, false)));
                for pos in 0..len {
                    assert_eq!(grid.differences.lookup(pos), (pos, (left, !left)));
                }
                let pane = grid.navigate(Navigation::Difference, true, GridPane::SplitLeft);
                assert_eq!(pane, (len > 0).then_some(if left { GridPane::SplitLeft } else { GridPane::SplitRight }));
                assert_eq!(grid.focus_position(), len.checked_sub(1));
                assert_eq!(grid.search_snapshot().search(".", || false).unwrap().len, len);
            }
        }
    }

    #[test]
    fn navigation_maps_visible_cells_to_source_and_copies_the_matching_side() {
        use GridPane::{SplitLeft, SplitRight, Unified};
        let make = |text: [&str; 4]| dataset([
            ("ID", numbers(&[1., 2., 3., 4.])),
            ("HIDDEN", (0..4).map(|_| Cell::Text("abc".into())).collect()),
            ("NOTE", text.into_iter().map(|s| Cell::Text(s.into())).collect()),
        ]);
        let mut grid = test_grid(DiffData::build(
            make(["ABC", "old", "abc", "AbC"]),
            make(["ABC", "复核aBc", "abc", "new"]),
        ));
        grid.set_column_hidden("HIDDEN", true);
        grid.apply_filter(FilterKey::Column("ID".into()), HashSet::from(["2".into(), "4".into()]), 4, false);
        assert_eq!(grid.differences.len, 2);
        assert_eq!(grid.navigate(Navigation::Difference, false, Unified), Some(Unified));
        assert_eq!(grid.selection.focus, Some((0, 1)));
        assert_eq!(grid.source_row(0).zip(grid.source_col(1)), Some((1, 2)));
        assert_eq!(grid.navigate(Navigation::Difference, true, SplitRight), Some(SplitRight));
        assert_eq!(grid.selection.focus, Some((1, 1)));
        assert_eq!(grid.differences.ordinal(grid.focus_position()), 2);

        let snapshot = grid.search_snapshot();
        assert_eq!(snapshot.search("复核", || false).unwrap().len, 1);
        grid.matches = snapshot.search(" AbC ", || false).unwrap();
        assert_eq!(grid.matches.len, 2);
        let pane = grid.navigate(Navigation::Search, false, SplitLeft).unwrap();
        assert_eq!(pane, SplitRight);
        assert_eq!(grid.split_pane_for_focus(), SplitRight);
        assert_eq!(grid.copy_selected_text(pane.default_copy_mode(), false), Some(("复核aBc".into(), 1)));
        assert_eq!(grid.navigate(Navigation::Search, true, pane), Some(SplitLeft));
        assert_eq!(grid.selection.focus, Some((1, 1)));

        grid.selection.click_cell(0, 0, true, false);
        grid.selection.click_cell(0, 1, false, true);
        assert_eq!(grid.focus_position(), None);
        assert_eq!(grid.navigate(Navigation::Search, false, Unified), Some(Unified));
        assert_eq!(grid.selection.focus, Some((0, 1)));
        assert_eq!(grid.selection.selected_count(2, 2), 1);
        grid.set_column_hidden("NOTE", true);
        assert_eq!(grid.matches.len, 0);
        assert_eq!(grid.search_snapshot().search("abc", || false).unwrap().len, 0);
        assert_eq!(grid.navigate(Navigation::Difference, false, Unified), None);
    }

    #[test]
    fn difference_index_matches_visible_cells_even_at_absent_row_column_intersections() {
        for right_ids in [&[1., 3.][..], &[]] {
            for reverse in [false, true] {
                for mask in 0..8 {
                    let a = dataset([("ID", numbers(&[1., 2., 3.])), ("L", numbers(&[4., 5., 6.]))]);
                    let b = dataset([("ID", numbers(right_ids)), ("R", numbers(right_ids))]);
                    let (left, right) = if reverse { (b, a) } else { (a, b) };
                    let hidden = ["ID", "L", "R"].into_iter().enumerate()
                        .filter(|(i, _)| mask & (1 << i) != 0)
                        .map(|(_, name)| name.to_owned()).collect();
                    let mut grid = test_grid(DiffData::build_visible(left, right, 0., hidden));
                    let mut expected_rows = Vec::new();
                    let mut count = 0;
                    for row in 0..grid.data.rows() {
                        let before = count;
                        for (vc, &col) in grid.visible_cols.iter().enumerate() {
                            let diff = grid.data.cell_diff(row, col);
                            let (l, r) = grid.data.cells(row, col);
                            let sides = if diff == CellDiff::Same { (false, false) } else { (l.is_some(), r.is_some()) };
                            assert_eq!(grid.differences.lookup(row * grid.visible_cols.len() + vc), (count, sides));
                            count += usize::from(diff != CellDiff::Same);
                        }
                        if count > before { expected_rows.push(row); }
                    }
                    assert_eq!(grid.data.diff_count, count);
                    assert_eq!(grid.differences.len, count);
                    grid.toggle_only_diffs();
                    assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), expected_rows);
                    assert_eq!(grid.differences.len, count);
                    grid.toggle_only_diffs();
                    assert_eq!(grid.visible_rows.len(), grid.data.rows());
                }
            }
        }
    }

    #[test]
    fn only_differences_tracks_filters_tolerance_and_hidden_columns() {
        let make = |values: &[f64]| dataset([("ID", numbers(&[1., 2., 3.])), ("N", numbers(values))]);
        let mut grid = test_grid(DiffData::build(make(&[10., 20., 30.]), make(&[10., 20.001, 31.])));
        grid.apply_filter(FilterKey::Column("ID".into()), HashSet::from(["1".into(), "2".into()]), 3, false);
        grid.toggle_only_diffs();
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), [1]);
        assert_eq!(grid.differences.neighbor(None, false), Some((1, (true, true))));
        assert_eq!(grid.search_snapshot().search("31", || false).unwrap().len, 0);
        grid.set_tolerance(0.01);
        assert!(grid.visible_rows.is_empty());
        assert_eq!(grid.differences.len, 0);
        grid.clear_all_filters();
        assert!(grid.only_diffs);
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), [2]);
        grid.set_column_hidden("N", true);
        assert!(grid.visible_rows.is_empty());
        grid.show_all_columns();
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), [2]);
        grid.toggle_only_diffs();
        assert_eq!(grid.differences.neighbor(None, false), Some((5, (true, true))));
    }

    #[test]
    fn search_uses_both_formatted_values_even_when_numbers_compare_equal() {
        let make = |n, date_fmt| {
            let mut data = dataset([
                ("DATE", numbers(&[23756.])), ("ONE_FMT", numbers(&[23756.])),
                ("ROUNDED", numbers(&[n])), ("RAW", numbers(&[n])),
            ]);
            data.formats[0] = date_fmt;
            data.formats[2] = SasFormat::from_parts(None, 5, 1);
            data
        };
        let ymd = SasFormat::from_parts(Some("YYMMDD"), 10, 0);
        let left = make(1.01, ymd.clone());
        let mut right = make(1.02, SasFormat::from_parts(Some("DATE"), 9, 0));
        right.formats[1] = ymd;
        let mut grid = test_grid(DiffData::build(left, right));
        let snapshot = grid.search_snapshot();
        let dates = snapshot.search("2025-01-15", || false).unwrap();
        assert_eq!(dates.len, 2);
        assert_eq!(dates.lookup(0).1, (true, false));
        assert_eq!(dates.lookup(1).1, (true, true));
        assert_eq!(snapshot.search("15JAN", || false).unwrap().lookup(0).1, (false, true));
        assert_eq!(snapshot.search("23756", || false).unwrap().len, 0);
        assert_eq!(snapshot.search("(1.02)", || false).unwrap().lookup(2).1, (false, true));
        grid.set_tolerance(0.1);
        assert_eq!(grid.differences.len, 0);
        let matches = grid.search_snapshot().search("1.02", || false).unwrap();
        assert_eq!(matches.len, 1);
        assert_eq!(matches.lookup(3).1, (false, true));
        assert_eq!(snapshot.search("1.02", || false).unwrap().len, 2);
    }

    #[test]
    fn search_cancels_without_publishing_partial_hits() {
        let data = dataset([("V", (0..2049).map(|_| Cell::Text("ABC".into())).collect())]);
        let mut grid = test_grid(DiffData::build(data, Dataset::default()));
        let snapshot = grid.search_snapshot();
        assert_eq!(snapshot.search("  ", || panic!("empty query scanned")).unwrap().len, 0);
        let checks = std::cell::Cell::new(0);
        assert!(snapshot.search("abc", || {
            checks.set(checks.get() + 1);
            checks.get() == 2
        }).is_none());
        grid.matches = snapshot.search("abc", || false).unwrap();
        assert_eq!(grid.matches.len, 2049);
        grid.set_column_hidden("V", true);
        assert_eq!(grid.matches.len, 0);
        assert_eq!(grid.search_snapshot().search("abc", || false).unwrap().len, 0);
    }

    #[test]
    fn refresh_keeps_intervening_view_edits_and_prunes_removed_columns() {
        let make = |v| dataset([
            ("ID", numbers(&[1., 2.])), ("TAG", numbers(&[0., 0.])), ("N", numbers(&[1., v])),
        ]);
        let mut grid = test_grid(DiffData::build(make(2.), make(3.)));
        let original = grid.view_options();
        let prepared = test_grid(DiffData::build(make(3.), make(4.)));
        grid.set_column_hidden("TAG", true);
        grid.apply_filter(FilterKey::Column("ID".into()), HashSet::from(["2".into()]), 2, false);
        grid.toggle_only_diffs();
        grid.selection.select_single(0, 1);
        grid.matches = grid.search_snapshot().search("3", || false).unwrap();
        grid.install_refresh(prepared, &original);
        assert!(grid.only_diffs && grid.data.is_upper_hidden("TAG"));
        assert_eq!(grid.active_filter_count(), 1);
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), [1]);
        assert_eq!(grid.visible_cols, [0, 2]);
        assert_eq!(grid.cell_text(1, 2).0, "3 → 4");
        assert_eq!(grid.matches.len, 0);
        assert_eq!(grid.focus_position(), None);

        let options = grid.view_options();
        let data = DiffData::build_visible(
            dataset([("N", numbers(&[1., 2.]))]), dataset([("N", numbers(&[3., 2.]))]),
            0., options.hidden.clone(),
        );
        let prepared = GridCore::new(data, options.filters.clone(), options.only_diffs);
        grid.selection.select_single(0, 1);
        grid.install_refresh(prepared, &options);
        assert!(grid.only_diffs && grid.filters.is_empty() && grid.data.hidden_columns.is_empty());
        assert_eq!(grid.focus_position(), None);
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), [0]);
        assert_eq!(grid.differences.len, 1);
    }

    #[test]
    fn trimmed_alignment_keeps_absolute_indices_across_multiple_hunks() {
        let make = |v: &[f64]| dataset([("N", numbers(v))]);
        let left = [0., 0., 1., 2., 3., 4., 5., 6., 6.];
        assert_eq!(DiffData::build(make(&left), make(&left)).diff_count, 0);
        for tolerance in [0., 0.01] {
            let delta = tolerance / 2.;
            let right = [delta, 0., 2., 3., 40., 5., 7., 6., 6. + delta];
            let data = DiffData::build_with_tolerance(make(&left), make(&right), tolerance);
            assert_eq!(data.diff_count, 3);
            assert_eq!(data.changed_cells, 1);
            assert_eq!(data.aligned_rows[2], AlignedRow { left: Some(2), right: None, diff: RowDiff::LeftOnly });
            assert_eq!(data.aligned_rows[3], AlignedRow { left: Some(3), right: Some(2), diff: RowDiff::Same });
            assert_eq!(data.aligned_rows[5], AlignedRow { left: Some(5), right: Some(4), diff: RowDiff::Changed });
            assert_eq!(data.aligned_rows[7], AlignedRow { left: None, right: Some(6), diff: RowDiff::RightOnly });
            assert!(data.aligned_rows.iter().filter_map(|r| r.left).eq(0..left.len()));
            assert!(data.aligned_rows.iter().filter_map(|r| r.right).eq(0..right.len()));
        }
    }

    #[test]
    fn highlights_only_the_changed_cells_at_full_numeric_precision() {
        let number = 3.25_f64;
        let next_number = f64::from_bits(number.to_bits() + 1);
        let left = dataset([("N", vec![Cell::Number(number), Cell::Number(5.)]), ("T", vec![Cell::Text("旧".into()), Cell::Text("x".into())])]);
        let right = dataset([("N", vec![Cell::Number(next_number), Cell::Number(5.)]), ("T", vec![Cell::Text("新".into()), Cell::Text("x".into())])]);
        let grid = test_grid(DiffData::build(left, right));
        assert_eq!(grid.data.diff_count, 2);
        assert!(grid.cell_text(0, 0).1);
        assert_eq!(grid.cell_text(0, 1), ("旧 → 新".into(), true));
        assert_eq!(grid.cell_text(1, 0), ("5".into(), false));
    }

    #[test]
    fn distinguishes_absent_rows_or_columns_from_sas_missing() {
        let left = dataset([("A", vec![Cell::Number(1.)]), ("LEFT", vec![Cell::Missing(None)])]);
        let right = dataset([("A", vec![Cell::Number(1.), Cell::Missing(Some('A'))]), ("RIGHT", vec![Cell::Number(3.), Cell::Number(4.)])]);
        let grid = test_grid(DiffData::build(left, right));
        assert_eq!(grid.data.rows(), 2);
        assert_eq!(grid.data.diff_count, 4);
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
        assert_eq!(character_cell(b"  ", sas_encoding(None)).display(), "");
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
    fn batch_pairs_exact_names_in_order_without_guessing_ambiguous_matches() {
        let pairs = pair_sas_files([
            vec!["a/VS.SAS7BDAT".into(), "a/B.sas7bdat".into(), "a/b.sas7bdat".into(), "a/C.sas7bdat".into()],
            vec!["b/vs.sas7bdat".into(), "b/b.sas7bdat".into(), "b/A.sas7bdat".into()],
        ]);
        assert_eq!(pairs.len(), 6);
        assert_eq!(pairs[5].paths, [Some("a/VS.SAS7BDAT".into()), Some("b/vs.sas7bdat".into())]);
        assert!(!pairs[5].ambiguous);
        assert!(pairs[1..4].iter().all(|p| p.ambiguous && p.paths.iter().flatten().count() == 1));
        let results: Vec<_> = pairs.into_iter().take(5).map(|p| BatchResult::run(p, &BatchOptions::default())).collect();
        assert_eq!(results[0].status(), "仅右文件");
        assert_eq!(results[4].status(), "仅左文件");
        assert!(results[1..4].iter().all(|r| r.note().contains("未自动配对")));
        assert!(results.iter().all(BatchResult::has_issue));
        assert!(pair_sas_files([vec![], vec![]]).is_empty());
    }

    #[test]
    fn batch_scan_ignores_other_extensions_and_isolates_read_errors() {
        let id = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("sas_diff_batch_{id}"));
        std::fs::create_dir(&dir).unwrap();
        std::fs::create_dir(dir.join("nested.sas7bdat")).unwrap();
        for name in ["a.SAS7BDAT", "nested.sas7bdat/v.sas7bdat", "b.sas7bdat", "c.sas7bdat.bak"] {
            std::fs::write(dir.join(name), b"not a dataset").unwrap();
        }
        let files = list_sas_files(&dir).unwrap();
        let pairs = pair_sas_files([files, vec![dir.join("a.SAS7BDAT")]]);
        let results: Vec<_> = pairs.into_iter().map(|p| BatchResult::run(p, &BatchOptions::default())).collect();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(results.len(), 2);
        assert!(results[0].note().starts_with("左侧："));
        assert_eq!(results[0].status(), "失败");
        assert_eq!(results[1].status(), "仅左文件");
        assert!(list_sas_files(&dir).is_err());
    }

    #[test]
    fn batch_counts_full_data_separately_from_properties_and_key_warnings() {
        let make = || with_metadata(dataset([("ID", numbers(&[1., 2.])), ("N", numbers(&[10., 20.]))]));
        let mut right = make();
        right.variables[1].label = Some("收缩压".into());
        right.metadata.as_mut().unwrap().file_label = None;
        let stats = ComparisonStats::from_data(&DiffData::build(make(), right));
        assert_eq!((stats.status, stats.fields, stats.variables, stats.diff_count), ("仅属性差异", 1, 1, 0));
        assert_eq!(stats.properties.len(), 2);
        assert_eq!(&stats.properties[1][2..], ["[未设置]", "收缩压"]);
        let right = with_metadata(dataset([("ID", numbers(&[2., 3.])), ("N", numbers(&[21., 30.]))]));
        let stats = ComparisonStats::from_data(&keyed(make(), right, &["ID"]));
        assert_eq!((stats.status, stats.rows, stats.cols), ("数据差异", [2, 2], [2, 2]));
        assert_eq!((stats.changed_rows, stats.extra_rows, stats.changed_cells, stats.diff_count), (1, [1, 1], 1, 5));
        assert!(stats.properties.is_empty());
        let issue = ComparisonStats::from_data(&keyed(make(), make(), &["MISSING"]));
        assert!(issue.has_issue() && issue.warning.contains("MISSING"));
        assert!(!ComparisonStats::from_data(&DiffData::build(make(), make())).has_issue());
        assert_eq!(ComparisonStats::from_data(&DiffData::build(dataset([]), dataset([]))).status, "无可比列");
    }

    fn report_dir(name: &str) -> PathBuf {
        let id = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("sas_diff_{name}_{}_{id}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        dir
    }

    #[test]
    fn settings_round_trip_only_application_preferences_and_keep_exact_tolerance() {
        let root = std::env::current_dir().unwrap();
        let mut prefs = Preferences {
            appearance: Appearance::Dark,
            view_mode: DiffViewMode::Split,
            numeric_tolerance: 0.0,
            detail_hex_mode: true,
            directories: [Some(root.join("左侧 目录")), Some(root.join("right"))],
            window_size: Some([660, 500]),
        };
        for tolerance in [0., 1e-6, 0.1_f64.next_up(), f64::from_bits(1), f64::MAX] {
            prefs.numeric_tolerance = tolerance;
            let json = prefs.json();
            assert_eq!(json.as_object().unwrap().len(), 7);
            assert_eq!(json["schema"], 1);
            assert_eq!(Preferences::from_json(&json), prefs);
            assert_eq!(Preferences::from_json(&json).numeric_tolerance.to_bits(), tolerance.to_bits());
        }
        let prefs = Preferences::from_json(&serde_json::json!({
            "appearance": "light", "numeric_tolerance": 0.125,
            "keys": ["ID"], "filters": ["A"], "file": "test.sas7bdat", "search": "test"
        }));
        assert_eq!(prefs, Preferences { appearance: Appearance::Light, numeric_tolerance: 0.125, ..Default::default() });
        assert!(!prefs.json().to_string().contains("test"));
    }

    #[test]
    fn settings_validate_each_field_without_discarding_other_values() {
        let root = std::env::current_dir().unwrap();
        let mut json = serde_json::json!({
            "appearance": "unknown", "view_mode": true, "detail_hex_mode": "true",
            "numeric_tolerance": "1e-7", "directories": ["../invalid", root], "window_size": [659, 500]
        });
        assert_eq!(Preferences::from_json(&json), Preferences {
            numeric_tolerance: 1e-7, directories: [None, Some(root.clone())], ..Default::default()
        });
        for invalid in serde_json::json!(["NaN", "inf", "-0.1", "1e", -1, {}, true, null]).as_array().unwrap() {
            json["numeric_tolerance"] = invalid.clone();
            assert_eq!(Preferences::from_json(&json).numeric_tolerance, 0.0);
        }
        for invalid in serde_json::json!([[660,499], [16385,500], [660], [800,600,1], [9999999999_u64,500], null]).as_array().unwrap() {
            json["window_size"] = invalid.clone();
            assert_eq!(Preferences::from_json(&json).window_size, None);
        }
        assert!(Preferences::folder(&format!("{}\0", root.display())).is_none());
        #[cfg(windows)]
        for invalid in [r"\\server\share", r"\\?\UNC\server\share", r"\\.\pipe\test", "C:relative"] {
            assert!(Preferences::folder(invalid).is_none());
        }
    }

    #[test]
    fn settings_flush_creates_and_replaces_once_per_revision() {
        let dir = report_dir("preferences");
        let path = dir.join("nested").join("settings.json");
        let (mut prefs, mut store) = SettingsStore::load(Some(path.clone()));
        assert_eq!(prefs, Preferences::default());
        assert!(store.notice.is_none());
        store.flush(&prefs);
        assert!(!path.exists());
        prefs.appearance = Appearance::Light;
        store.revision = 1;
        store.flush(&prefs);
        assert_eq!(SettingsStore::load(Some(path.clone())).0, prefs);
        prefs.view_mode = DiffViewMode::Split;
        store.revision = 3;
        store.flush(&prefs);
        let file = store.file.as_ref().unwrap();
        file.save(2, &Preferences::default()).unwrap();
        file.save(3, &Preferences::default()).unwrap();
        assert_eq!(SettingsStore::load(Some(path.clone())).0, prefs);
        assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn settings_recover_from_corruption_but_preserve_unreadable_and_future_files() {
        let dir = report_dir("settings_recovery");
        let path = dir.join("settings.json");
        for invalid in [b"{".as_slice(), b"[]", &[0xff]] {
            std::fs::write(&path, invalid).unwrap();
            let (prefs, mut store) = SettingsStore::load(Some(path.clone()));
            assert_eq!(prefs, Preferences::default());
            assert!(store.notice.is_some());
            store.flush(&prefs);
            assert_eq!(std::fs::read(&path).unwrap(), invalid);
            store.revision = 1;
            store.flush(&prefs);
            assert!(SettingsStore::load(Some(path.clone())).1.notice.is_none());
        }
        for bytes in [br#"{"schema":2,"view_mode":"split"}"#.to_vec(), vec![b' '; SettingsFile::LIMIT as usize + 10]] {
            std::fs::write(&path, &bytes).unwrap();
            let (prefs, mut store) = SettingsStore::load(Some(path.clone()));
            assert_eq!(prefs, Preferences::default());
            assert!(store.file.is_none() && store.notice.is_some());
            store.revision = 1;
            store.flush(&prefs);
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
        for unavailable in [None, Some(dir.clone())] {
            let (_, store) = SettingsStore::load(unavailable);
            assert!(store.file.is_none() && store.notice.is_some());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn settings_failed_replace_cleans_up_and_allows_retry() {
        let dir = report_dir("settings_retry");
        let path = dir.join("settings.json");
        let (prefs, store) = SettingsStore::load(Some(path.clone()));
        let file = store.file.unwrap();
        std::fs::create_dir(&path).unwrap();
        assert!(file.save(1, &prefs).is_err());
        assert!(path.is_dir());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir(&path).unwrap();
        file.save(1, &prefs).unwrap();
        let original = std::fs::read(&path).unwrap();
        let huge = dir.join("x".repeat(SettingsFile::LIMIT as usize));
        let invalid = Preferences { directories: [Some(huge), None], ..Default::default() };
        assert!(file.save(2, &invalid).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), original);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn report_xml(path: &Path) -> [String; 3] {
        let mut zip = zip::ZipArchive::new(File::open(path).unwrap()).unwrap();
        let mut read = |name: &str| {
            let mut text = String::new();
            zip.by_name(name).unwrap().read_to_string(&mut text).unwrap();
            text
        };
        assert!(read("[Content_Types].xml").contains("/xl/workbook.xml"));
        assert!(read("_rels/.rels").contains("xl/workbook.xml"));
        let book = read("xl/workbook.xml");
        assert!(book.find("汇总").unwrap() < book.find("单元格差异").unwrap());
        assert!(book.contains("属性差异"));
        assert!(read("xl/_rels/workbook.xml.rels").contains("worksheets/sheet3.xml"));
        [2, 1, 3].map(|i| read(&format!("xl/worksheets/sheet{i}.xml")))
    }

    #[test]
    fn xlsx_view_freezes_filters_keys_hidden_columns_and_actual_source_rows() {
        let dir = report_dir("scope");
        let make = |ids: &[f64], values: &[f64], h| {
            let mut d = with_metadata(dataset([("ID", numbers(ids)), ("X", numbers(values)), ("H", numbers(&[h; 3]))]));
            d.formats[1] = SasFormat::from_parts(None, 5, 1);
            d
        };
        let left = make(&[1., 2., 3.], &[10., 1.01, 30.], 1.);
        let mut right = make(&[2., 3., 1.], &[1.02, 31., 10.], 2.);
        right.variables[2].label = Some("隐藏列 <新>".into());
        right.metadata.as_mut().unwrap().file_label = None;
        let mut grid = test_grid(keyed(left, right, &["ID"]));
        grid.set_column_hidden("H", true);
        grid.apply_filter(FilterKey::Column("ID".into()), HashSet::from(["2".into()]), 3, false);
        grid.toggle_only_diffs();
        assert_eq!((grid.data.diff_count, grid.differences.len), (2, 1));
        let report = ExcelReport::current(&grid, [Some("左&.sas7bdat".into()), Some("右.sas7bdat".into())]);
        grid.set_tolerance(1.0);
        assert_eq!(grid.differences.len, 0);
        let path = report.save(&dir.join("筛选")).unwrap();
        assert_eq!(path, dir.join("筛选.xlsx"));
        let [summary, cells, properties] = report_xml(&path);
        assert!(summary.contains("左&amp;.sas7bdat") && summary.contains("1 项筛选 · 隐藏 1 列 · 只看差异"));
        for col in ["D", "E", "F", "H", "M", "N"] {
            assert!(summary.contains(&format!(r#"r="{col}2"><v>1</v>"#)));
        }
        assert_eq!(cells.matches("<row ").count(), 2);
        assert!(cells.contains(r#"r="C2"><v>2</v>"#) && cells.contains(r#"r="D2"><v>1</v>"#));
        assert!(cells.contains(">1.01</t>") && cells.contains(">1.02</t>"));
        assert!(!cells.contains(">H</t>") && !cells.contains(">31</t>"));
        assert_eq!(properties.matches("<row ").count(), 3);
        assert!(properties.contains("隐藏列 &lt;新&gt;") && properties.contains("[未设置]"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn xlsx_single_side_uses_text_for_formulas_missing_values_bytes_and_leading_zeros() {
        let dir = report_dir("values");
        let values = vec![Cell::Text("=SUM(1,2)".into()), Cell::Text(" 001<&>\r\n\t\u{1}_x0041_ ".into()),
            Cell::Text("00017".into()), Cell::Text("".into()), Cell::Missing(Some('A')),
            Cell::Missing(None), Cell::Bytes(vec![0, 255].into()), Cell::Number(1.0000000000000002)];
        let grid = test_grid(DiffData::build(Dataset::default(), dataset([("V", values)])));
        let report = ExcelReport::current(&grid, [None, Some("R.sas7bdat".into())]);
        let path = report.save(&dir.join("right.XLSX")).unwrap();
        let [summary, cells, props] = report_xml(&path);
        assert!(summary.contains("仅右文件") && summary.contains(r#"r="D2"><v>8</v>"#));
        assert_eq!(cells.matches("<row ").count(), 9);
        assert!(!cells.contains("<f>") && !cells.contains("r=\"C2\""));
        for s in ["[不存在]", ">.A</t>", ">.</t>", ">00017</t>", "0x00FF", "1.0000000000000002",
            ">=SUM(1,2)</t>", " 001&lt;&amp;&gt;&#13;\n\t_x0001__x005F_x0041_ ", "特殊缺失值", "仅右"] {
            assert!(cells.contains(s), "missing {s}");
        }
        assert_eq!(props.matches("<row ").count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn xlsx_empty_filters_and_hidden_columns_do_not_claim_agreement() {
        let dir = report_dir("empty");
        let mut grid = test_grid(DiffData::build(dataset([("V", numbers(&[1.]))]), dataset([("V", numbers(&[2.]))])));
        grid.apply_filter(FilterKey::RowStatus, HashSet::new(), 1, false);
        for status in ["无可见行", "无可见列"] {
            let report = ExcelReport::current(&grid, [Some("L".into()), Some("R".into())]);
            let path = report.save(&dir.join("empty.xlsx")).unwrap();
            let [summary, cells, _] = report_xml(&path);
            assert!(summary.contains(status) && summary.contains(r#"r="D2"><v>0</v>"#));
            assert_eq!(cells.matches("<row ").count(), 1);
            grid.clear_all_filters();
            grid.set_column_hidden("V", true);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn xlsx_batch_keeps_unpaired_files_errors_and_warnings_out_of_cell_counts() {
        let dir = report_dir("batch_report");
        let files = [dir.join("l.sas7bdat"), dir.join("r.sas7bdat")];
        for path in &files { std::fs::write(path, b"sample").unwrap(); }
        let mut batch = BatchState { total: 3, ..Default::default() };
        let single = BatchPair { paths: [Some(files[0].clone()), None], ambiguous: false };
        batch.results.push(Arc::new(BatchResult::run(single, &batch.options)));
        let bad = BatchPair { paths: [None, Some(files[1].clone())], ambiguous: true };
        batch.results.push(Arc::new(BatchResult::run(bad, &batch.options)));
        assert!(ExcelReport::batch(&batch).is_none());
        let make = || with_metadata(dataset([("N", numbers(&[1.]))]));
        let mut right = make();
        right.variables[0].label = Some("新标签".into());
        let stats = ComparisonStats::from_data(&keyed(make(), right, &["MISSING"]));
        let pair = BatchPair { paths: files.map(Some), ambiguous: false };
        batch.results.push(Arc::new(BatchResult { stamps: pair.stamps(), pair, outcome: Ok(Some(stats)) }));
        let path = ExcelReport::batch(&batch).unwrap().save(&dir.join("batch.xlsx")).unwrap();
        let [summary, cells, properties] = report_xml(&path);
        assert_eq!(summary.matches("<row ").count(), 4);
        for s in ["仅左文件", "未找到同名文件", "失败", "未自动配对", "仅属性差异", "MISSING"] { assert!(summary.contains(s)); }
        assert_eq!(cells.matches("<row ").count(), 1);
        assert_eq!(properties.matches("<row ").count(), 2);
        assert!(properties.contains("新标签"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn xlsx_rejects_changed_batch_sources_without_replacing_the_destination() {
        let dir = report_dir("stale");
        let path = dir.join("a.sas7bdat");
        let dest = dir.join("old.xlsx");
        std::fs::write(&path, b"before").unwrap();
        std::fs::write(&dest, b"keep").unwrap();
        let pair = BatchPair { paths: [Some(path.clone()), Some(path.clone())], ambiguous: false };
        let stats = ComparisonStats::from_data(&DiffData::build(dataset([("V", numbers(&[1.]))]), dataset([("V", numbers(&[2.]))])));
        let item = BatchResult { stamps: pair.stamps(), pair, outcome: Ok(Some(stats)) };
        let batch = BatchState { total: 1, results: vec![Arc::new(item)], ..Default::default() };
        let report = ExcelReport::batch(&batch).unwrap();
        std::fs::write(&path, b"after").unwrap();
        assert!(report.save(&dest).unwrap_err().to_string().contains("重新批量比较"));
        assert!(report.save(&dir.join("old")).unwrap_err().to_string().contains("已存在"));
        assert!(report.save(&path).unwrap_err().to_string().contains(".xlsx"));
        assert_eq!(std::fs::read(&path).unwrap(), b"after");
        assert_eq!(std::fs::read(&dest).unwrap(), b"keep");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn xlsx_rejects_oversize_text_and_detects_concurrent_destination_changes() {
        let dir = report_dir("limits");
        let dest = dir.join("out.xlsx");
        let make = |len| {
            let data = dataset([("N", vec![Cell::Text("汉".repeat(len).into())])]);
            ExcelReport::current(&test_grid(DiffData::build(data, Dataset::default())), [Some("L".into()), None])
        };
        make(32767).save(&dest).unwrap();
        let before = std::fs::read(&dest).unwrap();
        assert!(make(32768).save(&dest).unwrap_err().to_string().contains("32767"));
        assert_eq!(std::fs::read(&dest).unwrap(), before);
        let err = xlsx::save(&dest, |book| {
            make(1).write(book)?;
            std::fs::write(&dest, b"another writer")
        }).unwrap_err();
        assert!(err.to_string().contains("目标文件发生变化"));
        assert_eq!(std::fs::read(&dest).unwrap(), b"another writer");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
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
            ('\0', "00X"),
            ('\t', "09X"),
            ('\n', "0AX"),
            ('\r', "0DX"),
            ('\u{00A0}', "A0X"),
            ('\u{200B}', "200BX"),
            ('\u{3000}', "3000X"),
            ('\u{FEFF}', "FEFFX"),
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
                DetailSegment::InvisibleTag { hex: "09X".into(), changed: false },
                DetailSegment::Text { text: "b".into(), changed_ranges: vec![] },
                DetailSegment::InvisibleTag { hex: "0AX".into(), changed: false },
                DetailSegment::Text { text: "c".into(), changed_ranges: vec![] },
            ]
        );
        assert_eq!(
            build_detail_segments(&r),
            vec![
                DetailSegment::Text { text: "a".into(), changed_ranges: vec![] },
                DetailSegment::InvisibleTag { hex: "09X".into(), changed: false },
                DetailSegment::Text { text: "b".into(), changed_ranges: vec![] },
                DetailSegment::InvisibleTag { hex: "0DX".into(), changed: true },
                DetailSegment::InvisibleTag { hex: "0AX".into(), changed: false },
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
                DetailSegment::InvisibleTag { hex: "A0X".into(), changed: true },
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

    #[test]
    fn missing_values_render_as_distinct_tags_in_detail() {
        let (left, right) = build_detail_sides(
            Some(&Cell::Missing(Some('A'))),
            Some(&Cell::Number(1.5)),
            CellDiff::Changed,
            None,
            None,
            false,
        );
        assert_eq!(left.type_label, "特殊缺失值");
        assert_eq!(
            left.segments,
            Some(vec![DetailSegment::MissingTag {
                label: ".A".into(),
                changed: true,
            }])
        );
        assert_eq!(right.type_label, "数值");
        assert_eq!(
            right.segments,
            Some(vec![DetailSegment::Text {
                text: "1.5".into(),
                changed_ranges: vec![0..3],
            }])
        );

        let (left, right) = build_detail_sides(
            Some(&Cell::Missing(None)),
            Some(&Cell::Missing(None)),
            CellDiff::Same,
            None,
            None,
            false,
        );
        assert_eq!(left.type_label, "缺失值");
        assert_eq!(right.type_label, "缺失值");
        assert_eq!(
            left.segments,
            Some(vec![DetailSegment::MissingTag {
                label: ".".into(),
                changed: false,
            }])
        );
        assert_eq!(
            right.segments,
            Some(vec![DetailSegment::MissingTag {
                label: ".".into(),
                changed: false,
            }])
        );
    }

    #[test]
    fn filter_match_modes_cover_all_six_operators() {
        assert!(FilterMatchMode::Contains.matches("RGT-419B-102", "419b"));
        assert!(!FilterMatchMode::Contains.matches("RGT-419B-102", "999"));
        assert!(FilterMatchMode::StartsWith.matches("RGT-419B-102", "rgt"));
        assert!(!FilterMatchMode::StartsWith.matches("RGT-419B-102", "419b"));
        assert!(FilterMatchMode::EndsWith.matches("RGT-419B-102", "102"));
        assert!(!FilterMatchMode::EndsWith.matches("RGT-419B-102", "419b"));
        assert!(FilterMatchMode::NotContains.matches("RGT-419B-102", "999"));
        assert!(!FilterMatchMode::NotContains.matches("RGT-419B-102", "419b"));
        assert!(FilterMatchMode::NotStartsWith.matches("RGT-419B-102", "abc"));
        assert!(!FilterMatchMode::NotStartsWith.matches("RGT-419B-102", "rgt"));
        assert!(FilterMatchMode::NotEndsWith.matches("RGT-419B-102", "999"));
        assert!(!FilterMatchMode::NotEndsWith.matches("RGT-419B-102", "102"));
    }

    #[test]
    fn reload_and_tolerance_changes_discard_stale_selection() {
        let make = |values: &[f64]| dataset([("X", values.iter().copied().map(Cell::Number).collect())]);
        let mut grid = test_grid(DiffData::build(make(&[1., 2.]), make(&[1., 2.])));
        grid.selection.select_single(1, 0);
        assert_eq!(grid.copy_selected_text(CopyMode::Display, false), Some(("2".into(), 1)));
        grid.replace_data(DiffData::build(make(&[0., 1., 2.]), make(&[0.01, 1., 3.])));
        assert_eq!(grid.selection, CellSelection::default());
        assert_eq!(grid.copy_selected_text(CopyMode::Display, false), None);

        grid.apply_filter(FilterKey::RowStatus, HashSet::from(["~ 变更行".into()]), 2, false);
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![0, 2]);
        grid.selection.click_cell(0, 0, false, false);
        grid.set_tolerance(0.1);
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![2]);
        assert_eq!(grid.selection, CellSelection::default());
        assert_eq!(grid.copy_selected_text(CopyMode::LeftOnly, true), None);
    }

    #[test]
    fn empty_filter_matches_nothing_until_cleared() {
        let make = || dataset([("X", vec![Cell::Number(1.), Cell::Number(2.)])]);
        let mut grid = test_grid(DiffData::build(make(), make()));
        let key = FilterKey::Column("X".into());
        let options = grid.filter_options(&key);
        let selected = options.iter()
            .filter(|opt| FilterMatchMode::Contains.matches(&opt.value, "missing"))
            .map(|opt| opt.key.clone())
            .collect();
        grid.apply_filter(key.clone(), selected, options.len(), true);
        assert!(grid.visible_rows.is_empty());
        assert_eq!(grid.active_filter_count(), 1);
        assert!(grid.is_filtered(&key));
        assert_eq!(grid.filter_options(&key), options);
        assert!(grid.filter_options(&FilterKey::RowStatus).is_empty());
        grid.replace_data(DiffData::build(make(), make()));
        assert!(grid.visible_rows.is_empty());
        grid.clear_filter(&key);
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![0, 1]);

        grid.apply_filter(key.clone(), HashSet::new(), options.len(), false);
        assert!(grid.visible_rows.is_empty());
        grid.apply_filter(key.clone(), HashSet::from(["1".into(), "2".into()]), options.len(), false);
        assert!(!grid.is_filtered(&key));
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![0, 1]);
    }

    #[test]
    fn excel_filter_cascades_across_columns_and_row_status() {
        let left = dataset([
            ("SITE", vec![Cell::Text("S1".into()), Cell::Text("S1".into()), Cell::Text("S2".into()), Cell::Text("S2".into())]),
            ("VAL", vec![Cell::Number(1.), Cell::Number(2.), Cell::Number(3.), Cell::Number(4.)]),
            ("OLD_COL", vec![Cell::Number(10.), Cell::Number(20.), Cell::Number(30.), Cell::Number(40.)]),
        ]);
        let right = dataset([
            ("SITE", vec![Cell::Text("S1".into()), Cell::Text("S1".into()), Cell::Text("S2".into())]),
            ("VAL", vec![Cell::Number(1.), Cell::Number(9.), Cell::Number(3.)]),
        ]);
        let mut grid = test_grid(DiffData::build(left, right));
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![0, 1, 2, 3]);

        // Filter row status to changed + left-only
        let status_opts = grid.filter_options(&FilterKey::RowStatus);
        assert_eq!(status_opts.len(), 3);
        assert_eq!(status_opts[0].value, "~ 变更行");
        assert_eq!(status_opts[1].value, "- 仅左行");
        assert_eq!(status_opts[2].value, "无差异行");
        grid.apply_filter(
            FilterKey::RowStatus,
            HashSet::from(["~ 变更行".to_owned()]),
            status_opts.len(),
            false,
        );
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![1]);
        assert_eq!(grid.active_filter_count(), 1);

        // Cascading SITE options only reflect rows matching RowStatus filter
        let site_opts = grid.filter_options(&FilterKey::Column("SITE".into()));
        assert_eq!(site_opts.len(), 1);
        assert_eq!(site_opts[0].value, "S1");
        assert_eq!(site_opts[0].count, 1);

        // Filter OLD_COL as well, then replace_data without OLD_COL prunes it
        let old_col_key = FilterKey::Column("OLD_COL".into());
        grid.apply_filter(old_col_key.clone(), HashSet::from(["20".to_owned()]), 1, true);
        assert_eq!(grid.active_filter_count(), 2);
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![1]);

        let updated_left = dataset([
            ("SITE", vec![Cell::Text("S1".into()), Cell::Text("S1".into())]),
            ("VAL", vec![Cell::Number(1.), Cell::Number(2.)]),
        ]);
        let updated_right = dataset([
            ("SITE", vec![Cell::Text("S1".into()), Cell::Text("S1".into())]),
            ("VAL", vec![Cell::Number(1.), Cell::Number(8.)]),
        ]);
        grid.replace_data(DiffData::build(updated_left, updated_right));
        assert!(!grid.is_filtered(&old_col_key));
        assert!(grid.is_filtered(&FilterKey::RowStatus));
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![1]);

        // Clearing single filter and all filters restores all rows
        grid.clear_filter(&FilterKey::RowStatus);
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(grid.active_filter_count(), 0);
        grid.apply_filter(FilterKey::RowStatus, HashSet::from(["~ 变更行".to_owned()]), 2, false);
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![1]);
        grid.clear_all_filters();
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(grid.active_filter_count(), 0);
    }

    #[test]
    fn version_comparison_handles_prefix_and_prerelease() {
        assert!(is_newer_version("v0.2.0", "0.1.0"));
        assert!(is_newer_version("1.0.0", "0.9.9"));
        assert!(is_newer_version("v0.1.0.1", "0.1.0"));
        assert!(is_newer_version("0.1.0", "0.1.0-rc1"));
        assert!(!is_newer_version("v0.1.0", "0.1.0"));
        assert!(!is_newer_version("0.1.0-rc1", "0.1.0"));
        assert!(!is_newer_version("v0.0.9", "0.1.0"));
    }

    #[test]
    fn release_json_prefers_windows_zip_asset() {
        let json = r#"{
            "tag_name": "v0.2.0",
            "html_url": "https://github.com/fzxbl237/SasDataDiff/releases/tag/v0.2.0",
            "assets": [
                {"name": "source.tar.gz", "browser_download_url": "https://example.com/source.tar.gz", "size": 10},
                {"name": "sas-data-diff-0.2.0-windows-x64.zip", "browser_download_url": "https://example.com/win.zip", "size": 100},
                {"name": "sas-data-diff-0.2.0-linux-x64.tar.gz", "browser_download_url": "https://example.com/linux.tar.gz", "size": 50}
            ]
        }"#;
        let release = parse_release_json(json).unwrap();
        assert_eq!(release.version, "0.2.0");
        let asset = release.asset.unwrap();
        assert_eq!(asset.name, "sas-data-diff-0.2.0-windows-x64.zip");
        assert_eq!(asset.url, "https://example.com/win.zip");
        assert_eq!(asset.size, 100);

        let exe_only = r#"{
            "tag_name": "v0.3.0",
            "assets": [{"name": "sas-data-diff.exe", "browser_download_url": "https://example.com/app.exe"}]
        }"#;
        let release = parse_release_json(exe_only).unwrap();
        assert_eq!(release.asset.unwrap().name, "sas-data-diff.exe");

        assert!(parse_release_json("{}").is_err());
        assert!(parse_release_json("not json").is_err());
    }

    #[test]
    fn direct_exe_staging_preserves_same_named_download() {
        let dir = std::env::temp_dir().join(format!("sas-data-diff-exe-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let downloaded = dir.join("sas-data-diff.exe");
        for bytes in [b"MZ-first".as_slice(), b"MZ-next"] {
            std::fs::write(&downloaded, bytes).unwrap();
            let staged = stage_executable(&downloaded, "sas-data-diff.exe").unwrap();
            assert_ne!(staged.parent(), downloaded.parent());
            assert_eq!(std::fs::read(&downloaded).unwrap(), bytes);
            assert_eq!(std::fs::read(&staged).unwrap(), bytes);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn extracts_executable_from_update_zip() {
        use std::io::Write as _;

        let dir = std::env::temp_dir().join(format!("sas-data-diff-update-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let archive = dir.join("update.zip");
        let mut writer = zip::ZipWriter::new(File::create(&archive).unwrap());
        let options = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        writer.start_file("README.md", options).unwrap();
        writer.write_all(b"readme").unwrap();
        writer.start_file("sas-data-diff-0.2.0-windows-x64/sas-data-diff.exe", options).unwrap();
        writer.write_all(b"MZ-new-binary").unwrap();
        writer.finish().unwrap();

        let destination = dir.join("staged.exe");
        extract_executable_from_zip(&archive, "sas-data-diff.exe", &destination).unwrap();
        assert_eq!(std::fs::read(&destination).unwrap(), b"MZ-new-binary");
        let staged = stage_executable(&archive, "sas-data-diff.exe").unwrap();
        assert_eq!(std::fs::read(staged).unwrap(), b"MZ-new-binary");
        assert!(archive.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_numeric_tolerance_handles_decimals_scientific_and_invalid() {
        assert_eq!(parse_numeric_tolerance(""), Ok(0.0));
        assert_eq!(parse_numeric_tolerance("   "), Ok(0.0));
        assert_eq!(parse_numeric_tolerance("0"), Ok(0.0));
        assert_eq!(parse_numeric_tolerance("0.000001"), Ok(0.000001));
        assert_eq!(parse_numeric_tolerance(" 1e-6 "), Ok(1e-6));
        assert!(parse_numeric_tolerance("-0.1").is_err());
        assert!(parse_numeric_tolerance("NaN").is_err());
        assert!(parse_numeric_tolerance("inf").is_err());
        assert!(parse_numeric_tolerance("abc").is_err());
    }

    #[test]
    fn numeric_tolerance_treats_small_differences_as_equal() {
        let left = dataset([
            ("X", vec![Cell::Number(1.0), Cell::Number(2.0), Cell::Missing(None), Cell::Text("1.0".into())]),
            ("NOTE", vec![Cell::Text("a".into()), Cell::Text("b".into()), Cell::Text("c".into()), Cell::Text("d".into())]),
        ]);
        let right = dataset([
            ("X", vec![Cell::Number(1.0 + 5e-7), Cell::Number(2.0 + 1e-5), Cell::Missing(Some('A')), Cell::Number(1.0)]),
            ("NOTE", vec![Cell::Text("a".into()), Cell::Text("b".into()), Cell::Text("c".into()), Cell::Text("d".into())]),
        ]);

        let mut grid = test_grid(DiffData::build(left, right));
        assert_eq!(grid.data.changed_cells, 4);
        assert_eq!(grid.data.cell_diff(0, 0), CellDiff::Changed);
        assert_eq!(grid.data.row_diff(0), RowDiff::Changed);
        assert_eq!(grid.data.columns[0].changed_cells, 4);

        grid.apply_filter(
            FilterKey::RowStatus,
            HashSet::from(["~ 变更行".to_owned()]),
            2,
            false,
        );
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![0, 1, 2, 3]);

        // Tolerance 1e-6 hides the 5e-7 difference, keeps 1e-5, missing tag, and mixed types.
        grid.set_tolerance(1e-6);
        assert_eq!(grid.data.cell_diff(0, 0), CellDiff::Same);
        assert_eq!(grid.data.row_diff(0), RowDiff::Same);
        assert_eq!(grid.cell_text(0, 0), ("1".into(), false));
        assert_eq!(grid.data.cell_diff(1, 0), CellDiff::Changed);
        assert_eq!(grid.data.cell_diff(2, 0), CellDiff::Changed);
        assert_eq!(grid.data.cell_diff(3, 0), CellDiff::Changed);
        assert_eq!(grid.data.changed_cells, 3);
        assert_eq!(grid.data.changed_rows, 3);
        assert_eq!(grid.data.columns[0].changed_cells, 3);
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![1, 2, 3]);

        // Resetting tolerance back to exact (0.0) restores all 4 diffs.
        grid.set_tolerance(0.0);
        assert_eq!(grid.data.cell_diff(0, 0), CellDiff::Changed);
        assert_eq!(grid.data.changed_cells, 4);
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![0, 1, 2, 3]);

        // Exact boundary |a - b| == tolerance is NOT considered equal (strict `<`).
        let boundary = DiffData::build_with_tolerance(
            dataset([("V", vec![Cell::Number(1.0)])]),
            dataset([("V", vec![Cell::Number(2.0)])]),
            1.0,
        );
        assert_eq!(boundary.cell_diff(0, 0), CellDiff::Changed);
    }

    #[test]
    fn formats_numeric_sas_dates_times_and_disambiguates_rounded_diffs() {
        let yymmdd10 = SasFormat::from_parts(Some("YYMMDD"), 10, 0);
        let date9 = SasFormat::from_parts(Some("DATE"), 9, 0);
        let time5 = SasFormat::from_parts(Some("TIME"), 5, 0);
        let fixed51 = SasFormat::from_parts(None, 5, 1);

        let left = Dataset {
            metadata: None,
            variables: Vec::new(),
            names: vec!["ADT".into(), "ATM".into(), "AVAL".into()],
            formats: vec![yymmdd10.clone(), time5.clone(), fixed51.clone()],
            columns: vec![
                vec![Cell::Number(23756.0), Cell::Number(23756.0)],
                vec![Cell::Number(9.0 * 3600.0 + 30.0 * 60.0), Cell::Number(14.0 * 3600.0 + 5.0 * 60.0)],
                vec![Cell::Number(1.01), Cell::Number(2.0)],
            ],
            rows: 2,
        };
        let right = Dataset {
            metadata: None,
            variables: Vec::new(),
            names: vec!["ADT".into(), "ATM".into(), "AVAL".into()],
            formats: vec![date9.clone(), time5.clone(), fixed51.clone()],
            columns: vec![
                vec![Cell::Number(23756.0), Cell::Number(23757.0)],
                vec![Cell::Number(9.0 * 3600.0 + 30.0 * 60.0), Cell::Number(14.0 * 3600.0 + 15.0 * 60.0)],
                vec![Cell::Number(1.02), Cell::Number(2.0)],
            ],
            rows: 2,
        };

        let grid = test_grid(DiffData::build(left, right));

        // Same underlying date with different formats (YYMMDD10. vs DATE9.) is still Same.
        assert_eq!(grid.data.cell_diff(0, 0), CellDiff::Same);
        assert_eq!(grid.cell_text(0, 0), ("2025-01-15".into(), false));
        assert_eq!(grid.data.filter_cell_value(0, 0), "2025-01-15");

        // Changed dates show each side formatted with its own SAS format.
        assert_eq!(grid.data.cell_diff(1, 0), CellDiff::Changed);
        assert_eq!(grid.cell_text(1, 0), ("2025-01-15 → 16JAN2025".into(), true));

        // TIME5. formatted values.
        assert_eq!(grid.cell_text(0, 1), ("9:30".into(), false));
        assert_eq!(grid.cell_text(1, 1), ("14:05 → 14:15".into(), true));

        // 1.01 vs 1.02 both round to 1.0 under 5.1 -> disambiguated with raw values.
        assert_eq!(grid.data.cell_diff(0, 2), CellDiff::Changed);
        assert_eq!(grid.cell_text(0, 2), ("1.0 (1.01) → 1.0 (1.02)".into(), true));
        assert_eq!(grid.cell_text(1, 2), ("2.0".into(), false));

        // Detail panel shows formatted value plus format spec and raw value hint.
        let (l_detail, r_detail) = build_detail_sides(
            Some(&Cell::Number(23756.0)),
            Some(&Cell::Number(23757.0)),
            CellDiff::Changed,
            yymmdd10.as_ref(),
            date9.as_ref(),
            false,
        );
        assert_eq!(l_detail.meta_hint.as_deref(), Some("YYMMDD10. · 原始 23756"));
        assert_eq!(r_detail.meta_hint.as_deref(), Some("DATE9. · 原始 23757"));
    }

    #[test]
    fn detail_hex_mode_pairs_chars_with_hex_tags_and_preserves_diff() {
        let (left, right) = build_detail_sides(
            Some(&Cell::Text("R中 \n1".into())),
            Some(&Cell::Text("R中 \n7".into())),
            CellDiff::Changed,
            None,
            None,
            true,
        );
        assert_eq!(
            left.segments,
            Some(vec![
                DetailSegment::CharHex {
                    display: Some("R".into()),
                    hex: "52X".into(),
                    changed: false,
                },
                DetailSegment::CharHex {
                    display: Some("中".into()),
                    hex: "4E2DX".into(),
                    changed: false,
                },
                DetailSegment::CharHex {
                    display: Some("␣".into()),
                    hex: "20X".into(),
                    changed: false,
                },
                DetailSegment::CharHex {
                    display: None,
                    hex: "0AX".into(),
                    changed: false,
                },
                DetailSegment::CharHex {
                    display: Some("1".into()),
                    hex: "31X".into(),
                    changed: true,
                },
            ])
        );
        assert_eq!(
            right.segments,
            Some(vec![
                DetailSegment::CharHex {
                    display: Some("R".into()),
                    hex: "52X".into(),
                    changed: false,
                },
                DetailSegment::CharHex {
                    display: Some("中".into()),
                    hex: "4E2DX".into(),
                    changed: false,
                },
                DetailSegment::CharHex {
                    display: Some("␣".into()),
                    hex: "20X".into(),
                    changed: false,
                },
                DetailSegment::CharHex {
                    display: None,
                    hex: "0AX".into(),
                    changed: false,
                },
                DetailSegment::CharHex {
                    display: Some("7".into()),
                    hex: "37X".into(),
                    changed: true,
                },
            ])
        );

        let (missing_l, missing_r) = build_detail_sides(
            Some(&Cell::Missing(Some('A'))),
            Some(&Cell::Missing(None)),
            CellDiff::Changed,
            None,
            None,
            true,
        );
        assert_eq!(
            missing_l.segments,
            Some(vec![DetailSegment::MissingTag {
                label: ".A".into(),
                changed: true,
            }])
        );
        assert_eq!(
            missing_r.segments,
            Some(vec![DetailSegment::MissingTag {
                label: ".".into(),
                changed: true,
            }])
        );
    }

    #[test]
    fn cell_selection_supports_drag_shift_ctrl_rows_columns_and_select_all() {
        let mut sel = CellSelection::default();
        assert!(!sel.has_selection(5, 4));

        // Single click
        sel.click_cell(1, 1, false, false);
        assert_eq!(sel.selected_count(5, 4), 1);
        assert!(sel.is_selected(1, 1));
        assert!(sel.row_has_selection(1, 4));
        assert!(!sel.row_has_selection(0, 4));

        // Drag rectangle (1,1)..=(2,3)
        assert!(sel.drag_to_cell(2, 3));
        assert!(!sel.drag_to_cell(2, 3));
        assert_eq!(sel.selected_count(5, 4), 6);
        assert!(sel.is_selected(2, 2));
        sel.end_drag();
        assert!(!sel.drag_to_cell(4, 3));

        // Shift+Click extends from anchor (1,1) to (3,2)
        sel.click_cell(3, 2, true, false);
        assert_eq!(sel.selected_count(5, 4), 6);
        assert!(sel.is_selected(3, 1));
        assert!(!sel.is_selected(2, 3));

        // Ctrl+Click toggles off one cell inside range, then adds a disjoint cell
        sel.click_cell(2, 1, false, true);
        assert_eq!(sel.selected_count(5, 4), 5);
        assert!(!sel.is_selected(2, 1));
        sel.click_cell(0, 3, false, true);
        assert_eq!(sel.selected_count(5, 4), 6);
        assert!(sel.is_selected(0, 3));
        assert!(!sel.is_selected(2, 1));

        // Row click & drag
        sel.click_row(1, 4, false, false);
        assert_eq!(sel.selected_count(5, 4), 4);
        assert!(sel.drag_to_row(2, 4));
        assert_eq!(sel.selected_count(5, 4), 8);

        // Column select
        sel.select_column(2, 5, false, false);
        assert_eq!(sel.selected_count(5, 4), 5);
        assert!(sel.is_selected(4, 2));
        assert!(!sel.is_selected(4, 1));

        // Select all & Shift+Arrow extend
        sel.select_all(5, 4);
        assert_eq!(sel.selected_count(5, 4), 20);
        sel.click_cell(1, 1, false, false);
        sel.extend_focus(2, 2);
        assert_eq!(sel.selected_count(5, 4), 4);

        // Clamp shrinks selection when filtered rows decrease
        sel.clamp(2, 2);
        assert_eq!(sel.selected_count(2, 2), 1);
        assert!(sel.is_selected(1, 1));
        sel.clamp(0, 2);
        assert!(!sel.has_selection(5, 4));
    }

    #[test]
    fn copies_selected_cells_as_tsv_without_quotes_and_escapes_special_chars() {
        let left = dataset([
            ("A", vec![Cell::Text("hello".into()), Cell::Text("tab\there".into()), Cell::Text("old".into())]),
            ("B", vec![Cell::Number(10.0), Cell::Text("say \"hi\"".into()), Cell::Missing(None)]),
            ("C", vec![Cell::Text("line1\nline2".into()), Cell::Text("x".into()), Cell::Number(3.0)]),
        ]);
        let right = dataset([
            ("A", vec![Cell::Text("hello".into()), Cell::Text("tab\there".into()), Cell::Text("new".into())]),
            ("B", vec![Cell::Number(10.0), Cell::Text("say \"hi\"".into()), Cell::Missing(None)]),
            ("C", vec![Cell::Text("line1\nline2".into()), Cell::Text("x".into()), Cell::Number(3.0)]),
        ]);
        let mut grid = test_grid(DiffData::build(left, right));

        // Single cell verbatim copy without surrounding double quotes
        grid.selection.select_single(0, 0);
        assert_eq!(
            grid.copy_selected_text(CopyMode::Display, false),
            Some(("hello".into(), 1))
        );

        // Rectangular selection with and without headers
        grid.selection.click_cell(0, 0, false, false);
        grid.selection.drag_to_cell(1, 1);
        assert_eq!(
            grid.copy_selected_text(CopyMode::Display, false),
            Some(("hello\t10\n\"tab\there\"\t\"say \"\"hi\"\"\"".into(), 4))
        );
        assert_eq!(
            grid.copy_selected_text(CopyMode::Display, true),
            Some(("A\tB\nhello\t10\n\"tab\there\"\t\"say \"\"hi\"\"\"".into(), 4))
        );

        // Non-contiguous multi-cell TSV copy leaves unselected slots empty
        grid.selection.click_cell(0, 0, false, false);
        grid.selection.click_cell(2, 2, false, true);
        assert_eq!(
            grid.copy_selected_text(CopyMode::Display, false),
            Some(("hello\t\n\t3".into(), 2))
        );

        // Changed cell supports Display, LeftOnly, RightOnly modes
        grid.selection.select_single(2, 0);
        assert_eq!(
            grid.copy_selected_text(CopyMode::Display, false),
            Some(("old → new".into(), 1))
        );
        assert_eq!(
            grid.copy_selected_text(CopyMode::LeftOnly, false),
            Some(("old".into(), 1))
        );
        assert_eq!(
            grid.copy_selected_text(CopyMode::RightOnly, false),
            Some(("new".into(), 1))
        );

        // Cell containing newline is RFC 4180 escaped in multi-cell TSV, verbatim in single cell
        grid.selection.select_single(0, 2);
        assert_eq!(
            grid.copy_selected_text(CopyMode::Display, false),
            Some(("line1\nline2".into(), 1))
        );
        assert_eq!(
            grid.copy_selected_text(CopyMode::Display, true),
            Some(("C\n\"line1\nline2\"".into(), 1))
        );
    }

    #[test]
    fn deferred_table_sync_events_preserve_multi_selection_and_drag_mode() {
        let left = dataset([
            ("A", vec![Cell::Number(1.), Cell::Number(2.), Cell::Number(3.)]),
            ("B", vec![Cell::Number(4.), Cell::Number(5.), Cell::Number(6.)]),
            ("C", vec![Cell::Number(7.), Cell::Number(8.), Cell::Number(9.)]),
        ]);
        let right = dataset([
            ("A", vec![Cell::Number(1.), Cell::Number(2.), Cell::Number(3.)]),
            ("B", vec![Cell::Number(4.), Cell::Number(5.), Cell::Number(6.)]),
            ("C", vec![Cell::Number(7.), Cell::Number(8.), Cell::Number(9.)]),
        ]);
        let core = Rc::new(RefCell::new(test_grid(DiffData::build(left, right))));
        let mut grid = Grid::new(
            core.clone(),
            GridPane::Unified,
            Rc::new(|_, _, _, _| {}),
            Rc::new(|_, _, _, _| {}),
            Rc::new(|_, _, _| {}),
        );

        // Mouse down starts drag and queues a deferred SelectCell event.
        core.borrow_mut().selection.click_cell(0, 0, false, false);
        grid.synced_table_events += 1;
        assert_eq!(core.borrow().selection.drag_mode, DragMode::Cells);

        // Deferred SelectCell must NOT wipe drag_mode or selection.
        assert!(grid.on_table_select_cell(0, 0));
        assert_eq!(grid.synced_table_events, 0);
        assert_eq!(core.borrow().selection.drag_mode, DragMode::Cells);

        // Dragging to (1, 2) selects a 2x3 rectangle; deferred SelectCell preserves all 6 cells.
        assert!(core.borrow_mut().selection.drag_to_cell(1, 2));
        grid.synced_table_events += 1;
        assert!(grid.on_table_select_cell(1, 2));
        assert_eq!(core.borrow().selection.selected_count(3, 3), 6);

        // Ctrl+Click deselecting focus cell queues deferred ClearSelection; remaining 5 stay selected.
        core.borrow_mut().selection.click_cell(1, 2, false, true);
        assert_eq!(core.borrow().selection.selected_count(3, 3), 5);
        grid.synced_table_events += 1;
        assert!(grid.on_table_clear_selection());
        assert_eq!(core.borrow().selection.selected_count(3, 3), 5);

        // Unsynced SelectCell (keyboard arrow) collapses selection to that single cell.
        assert!(!grid.on_table_select_cell(2, 1));
        assert_eq!(core.borrow().selection.selected_count(3, 3), 1);
        assert!(core.borrow().selection.is_selected(2, 1));

        // Unsynced ClearSelection (Escape) clears all selection.
        assert!(!grid.on_table_clear_selection());
        assert_eq!(core.borrow().selection.selected_count(3, 3), 0);
    }

    #[test]
    fn agreement_requires_visible_shared_columns_and_reports_scope() {
        let make = |value| dataset([("ID", vec![Cell::Number(1.)]), ("X", vec![Cell::Number(value)])]);
        let mut diff = DiffData::build(make(2.), make(2.01));
        assert_eq!(diff.agreement_label(), None);
        diff.set_column_hidden("X", true);
        assert_eq!(diff.agreement_label(), Some("可见列一致"));
        diff.set_column_hidden("ID", true);
        assert_eq!(diff.visible_column_count(), 0);
        assert!(!diff.has_visible_shared_columns());
        assert_eq!(diff.agreement_label(), None);
        assert_eq!(diff.row_status_label(0), "未比较行");
        diff.set_tolerance(0.1);
        assert_eq!(diff.agreement_label(), None);
        diff.set_column_hidden("X", false);
        assert_eq!(diff.agreement_label(), Some("可见列在数值容差内一致"));
        assert_eq!(diff.row_status_label(0), "无差异行");
        diff.show_all_columns();
        assert_eq!(diff.agreement_label(), Some("数值容差内一致"));
        diff.set_tolerance(0.);
        assert_eq!(diff.agreement_label(), None);
        assert_eq!(DiffData::build(make(2.), make(2.)).agreement_label(), Some("完全一致"));

        let disjoint = DiffData::build(dataset([("A", vec![])]), dataset([("B", vec![])]));
        assert!(!disjoint.has_visible_shared_columns());
        assert_eq!(disjoint.agreement_label(), None);
    }

    #[test]
    fn hidden_columns_are_excluded_from_diff_view_filters_and_copy() {
        let left = dataset([
            ("ID", vec![Cell::Number(1.), Cell::Number(2.)]),
            ("VAL", vec![Cell::Text("old".into()), Cell::Text("same".into())]),
            ("L_ONLY", vec![Cell::Number(10.), Cell::Number(20.)]),
        ]);
        let right = dataset([
            ("ID", vec![Cell::Number(1.), Cell::Number(2.)]),
            ("VAL", vec![Cell::Text("new".into()), Cell::Text("same".into())]),
            ("R_ONLY", vec![Cell::Number(100.), Cell::Number(200.)]),
        ]);
        let mut grid = test_grid(DiffData::build(left, right));
        assert_eq!(grid.visible_cols, vec![0, 1, 2, 3]);
        assert_eq!(grid.data.changed_cells, 1);
        assert_eq!(grid.data.left_only_cols, 1);
        assert_eq!(grid.data.right_only_cols, 1);
        assert_eq!(grid.data.changed_rows, 1);
        assert_eq!(grid.data.row_diff(0), RowDiff::Changed);
        assert_eq!(grid.data.diff_count, 5);

        // Apply a filter on VAL and on RowStatus = changed.
        grid.apply_filter(
            FilterKey::Column("VAL".into()),
            HashSet::from(["old → new".to_owned()]),
            2,
            false,
        );
        grid.apply_filter(
            FilterKey::RowStatus,
            HashSet::from(["~ 变更行".to_owned()]),
            2,
            false,
        );
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![0]);

        // Hide VAL: drops its filter, excludes it from diff & row status, updates visible_cols.
        assert!(grid.set_column_hidden("VAL", true));
        assert!(!grid.is_filtered(&FilterKey::Column("VAL".into())));
        assert_eq!(grid.visible_cols, vec![0, 2, 3]);
        assert_eq!(grid.source_col(1), Some(2));
        assert_eq!(grid.data.changed_cells, 0);
        assert_eq!(grid.data.changed_cols, 0);
        assert_eq!(grid.data.changed_rows, 0);
        assert_eq!(grid.data.row_diff(0), RowDiff::Same);
        assert_eq!(grid.data.diff_count, 4);
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), Vec::<usize>::new()); // Row 0 is no longer changed.

        grid.clear_all_filters();
        assert_eq!(grid.visible_rows.iter().collect::<Vec<_>>(), vec![0, 1]);

        // Hide both one-sided columns -> datasets are completely equal.
        assert!(grid.set_column_hidden("L_ONLY", true));
        assert!(grid.set_column_hidden("R_ONLY", true));
        assert_eq!(grid.visible_cols, vec![0]);
        assert_eq!(grid.data.hidden_column_count(), 3);
        assert_eq!(grid.data.visible_column_count(), 1);
        assert_eq!(grid.data.diff_count, 0);
        assert_eq!(grid.data.left_only_cols, 0);
        assert_eq!(grid.data.right_only_cols, 0);

        // Select all & copy only includes visible column (ID).
        grid.selection.select_all(grid.visible_rows.len(), grid.visible_cols.len());
        assert_eq!(
            grid.copy_selected_text(CopyMode::Display, true),
            Some(("ID\n1\n2".into(), 2))
        );

        // Live reload preserves still-existing hidden columns and prunes removed ones.
        let reloaded_left = dataset([
            ("ID", vec![Cell::Number(1.), Cell::Number(2.)]),
            ("VAL", vec![Cell::Text("a".into()), Cell::Text("b".into())]),
        ]);
        let reloaded_right = dataset([
            ("ID", vec![Cell::Number(1.), Cell::Number(2.)]),
            ("VAL", vec![Cell::Text("c".into()), Cell::Text("b".into())]),
        ]);
        grid.replace_data(DiffData::build(reloaded_left, reloaded_right));
        assert!(grid.data.is_upper_hidden("VAL"));
        assert!(!grid.data.is_upper_hidden("L_ONLY"));
        assert!(!grid.data.is_upper_hidden("R_ONLY"));
        assert_eq!(grid.visible_cols, vec![0]);
        assert_eq!(grid.data.diff_count, 0);

        // Showing all columns restores VAL and recomputes its diff.
        assert!(grid.show_all_columns());
        assert_eq!(grid.visible_cols, vec![0, 1]);
        assert_eq!(grid.data.hidden_column_count(), 0);
        assert_eq!(grid.data.diff_count, 1);
        assert_eq!(grid.data.changed_cells, 1);
        assert_eq!(grid.data.row_diff(0), RowDiff::Changed);
    }

    #[test]
    fn fallback_pairs_use_actual_cell_diffs_for_row_status_and_filtering() {
        let make = |other, middle| {
            let values = (0..600)
                .map(|i| Cell::Number(if (250..300).contains(&i) { middle } else { other }))
                .collect();
            dataset([("X", values)])
        };
        for (middle, tolerance) in [(3.0, 0.0), (3.0001, 0.001)] {
            let diff = DiffData::build_with_tolerance(make(1., 3.), make(2., middle), tolerance);
            assert_eq!(diff.rows(), 600);
            assert_eq!(diff.changed_cells, 550);
            assert_eq!(diff.changed_rows, 550);
            assert!((250..300).all(|row| diff.row_diff(row) == RowDiff::Same));
            let mut grid = test_grid(diff);
            let options = grid.filter_options(&FilterKey::RowStatus);
            assert_eq!(options[0].count, 550);
            assert_eq!(options[1].count, 50);
            grid.apply_filter(FilterKey::RowStatus, HashSet::from(["~ 变更行".into()]), options.len(), false);
            assert_eq!(grid.visible_rows.len(), 550);
            assert!(grid.visible_rows.iter().all(|row| grid.data.cell_diff(row, 0) == CellDiff::Changed));
        }
    }

    #[test]
    fn aligns_inserted_deleted_and_modified_rows_like_git_diff() {
        // User's exact scenario: A has [R1, R2, R3], B has [R1, R3].
        // A's row 2 must be marked LeftOnly, and A's row 3 aligns with B's row 2 as Same.
        let left = dataset([
            ("ID", vec![Cell::Number(1.), Cell::Number(2.), Cell::Number(3.)]),
            ("VAL", vec![Cell::Text("a".into()), Cell::Text("b".into()), Cell::Text("c".into())]),
        ]);
        let right = dataset([
            ("ID", vec![Cell::Number(1.), Cell::Number(3.)]),
            ("VAL", vec![Cell::Text("a".into()), Cell::Text("c".into())]),
        ]);
        let diff = DiffData::build(left, right);
        assert_eq!(diff.aligned_rows.len(), 3);
        assert_eq!(diff.aligned_rows[0], AlignedRow { left: Some(0), right: Some(0), diff: RowDiff::Same });
        assert_eq!(diff.aligned_rows[1], AlignedRow { left: Some(1), right: None, diff: RowDiff::LeftOnly });
        assert_eq!(diff.aligned_rows[2], AlignedRow { left: Some(2), right: Some(1), diff: RowDiff::Same });
        assert_eq!(diff.left_only_rows, 1);
        assert_eq!(diff.right_only_rows, 0);
        assert_eq!(diff.changed_rows, 0);
        assert_eq!(diff.changed_cells, 0);
        assert_eq!(diff.changed_cols, 0);
        assert_eq!(diff.diff_count, 2); // 1 missing row across 2 shared columns
        assert_eq!(diff.row_gutter_label(0), "1");
        assert_eq!(diff.row_gutter_label(1), "2");
        assert_eq!(diff.row_gutter_label(2), "3/2");
        assert_eq!(diff.row_detail_label(1), "左第 2 行");
        assert_eq!(diff.row_detail_label(2), "左第 3 行 / 右第 2 行");

        // Symmetric insertion in B: A has [R1, R3], B has [R1, R2, R3].
        let diff = DiffData::build(
            dataset([("ID", vec![Cell::Number(1.), Cell::Number(3.)])]),
            dataset([("ID", vec![Cell::Number(1.), Cell::Number(2.), Cell::Number(3.)])]),
        );
        assert_eq!(diff.aligned_rows[0], AlignedRow { left: Some(0), right: Some(0), diff: RowDiff::Same });
        assert_eq!(diff.aligned_rows[1], AlignedRow { left: None, right: Some(1), diff: RowDiff::RightOnly });
        assert_eq!(diff.aligned_rows[2], AlignedRow { left: Some(1), right: Some(2), diff: RowDiff::Same });
        assert_eq!(diff.row_gutter_label(2), "2/3");

        // Multiple scattered deletions with duplicate rows: [X, Y, X, Z, X] vs [X, X, X].
        let diff = DiffData::build(
            dataset([("V", vec![
                Cell::Text("X".into()),
                Cell::Text("Y".into()),
                Cell::Text("X".into()),
                Cell::Text("Z".into()),
                Cell::Text("X".into()),
            ])]),
            dataset([("V", vec![
                Cell::Text("X".into()),
                Cell::Text("X".into()),
                Cell::Text("X".into()),
            ])]),
        );
        assert_eq!(diff.left_only_rows, 2);
        assert_eq!(diff.changed_rows, 0);
        assert_eq!(diff.row_diff(0), RowDiff::Same);
        assert_eq!(diff.row_diff(1), RowDiff::LeftOnly);
        assert_eq!(diff.row_diff(2), RowDiff::Same);
        assert_eq!(diff.row_diff(3), RowDiff::LeftOnly);
        assert_eq!(diff.row_diff(4), RowDiff::Same);

        // Mixed modification + deletion inside a hunk pairs the most similar row.
        let diff = DiffData::build(
            dataset([
                ("ID", vec![Cell::Number(1.), Cell::Number(2.), Cell::Number(99.), Cell::Number(3.)]),
                ("VAL", vec![Cell::Text("a".into()), Cell::Text("old".into()), Cell::Text("extra".into()), Cell::Text("c".into())]),
            ]),
            dataset([
                ("ID", vec![Cell::Number(1.), Cell::Number(2.), Cell::Number(3.)]),
                ("VAL", vec![Cell::Text("a".into()), Cell::Text("new".into()), Cell::Text("c".into())]),
            ]),
        );
        assert_eq!(diff.aligned_rows[0], AlignedRow { left: Some(0), right: Some(0), diff: RowDiff::Same });
        assert_eq!(diff.aligned_rows[1], AlignedRow { left: Some(1), right: Some(1), diff: RowDiff::Changed });
        assert_eq!(diff.aligned_rows[2], AlignedRow { left: Some(2), right: None, diff: RowDiff::LeftOnly });
        assert_eq!(diff.aligned_rows[3], AlignedRow { left: Some(3), right: Some(2), diff: RowDiff::Same });
        assert_eq!(diff.changed_rows, 1);
        assert_eq!(diff.left_only_rows, 1);

        // Hiding a differing audit column triggers re-alignment immediately.
        let mut grid = test_grid(DiffData::build(
            dataset([
                ("ID", vec![Cell::Number(1.), Cell::Number(2.), Cell::Number(3.)]),
                ("AUDIT", vec![Cell::Text("t1".into()), Cell::Text("t2".into()), Cell::Text("t3".into())]),
            ]),
            dataset([
                ("ID", vec![Cell::Number(1.), Cell::Number(3.)]),
                ("AUDIT", vec![Cell::Text("u1".into()), Cell::Text("u2".into())]),
            ]),
        ));
        assert!(grid.set_column_hidden("AUDIT", true));
        assert_eq!(grid.data.aligned_rows[0], AlignedRow { left: Some(0), right: Some(0), diff: RowDiff::Same });
        assert_eq!(grid.data.aligned_rows[1], AlignedRow { left: Some(1), right: None, diff: RowDiff::LeftOnly });
        assert_eq!(grid.data.aligned_rows[2], AlignedRow { left: Some(2), right: Some(1), diff: RowDiff::Same });
        assert_eq!(grid.data.changed_rows, 0);
        assert_eq!(grid.data.left_only_rows, 1);

        // Numeric tolerance alignment matches rows within tolerance as Same.
        let diff = DiffData::build_with_tolerance(
            dataset([("X", vec![Cell::Number(1.0), Cell::Number(2.0), Cell::Number(3.0)])]),
            dataset([("X", vec![Cell::Number(1.0 + 5e-7), Cell::Number(3.0 - 5e-7)])]),
            1e-6,
        );
        assert_eq!(diff.aligned_rows[0], AlignedRow { left: Some(0), right: Some(0), diff: RowDiff::Same });
        assert_eq!(diff.aligned_rows[1], AlignedRow { left: Some(1), right: None, diff: RowDiff::LeftOnly });
        assert_eq!(diff.aligned_rows[2], AlignedRow { left: Some(2), right: Some(1), diff: RowDiff::Same });
        assert_eq!(diff.changed_rows, 0);
        assert_eq!(diff.left_only_rows, 1);
    }

    #[test]
    fn split_panes_project_side_gutters_and_copy_modes_from_shared_core() {
        let left = dataset([
            ("ID", vec![Cell::Number(1.), Cell::Number(2.), Cell::Number(3.)]),
            ("VAL", vec![Cell::Text("a".into()), Cell::Text("b".into()), Cell::Text("old".into())]),
        ]);
        let right = dataset([
            ("ID", vec![Cell::Number(1.), Cell::Number(3.)]),
            ("VAL", vec![Cell::Text("a".into()), Cell::Text("new".into())]),
        ]);
        let core = Rc::new(RefCell::new(test_grid(DiffData::build(left, right))));
        let split_left = Grid::new(
            core.clone(),
            GridPane::SplitLeft,
            Rc::new(|_, _, _, _| {}),
            Rc::new(|_, _, _, _| {}),
            Rc::new(|_, _, _| {}),
        );
        let split_right = Grid::new(
            core.clone(),
            GridPane::SplitRight,
            Rc::new(|_, _, _, _| {}),
            Rc::new(|_, _, _, _| {}),
            Rc::new(|_, _, _| {}),
        );

        // Side gutters track each dataset's own row numbers with None on filler rows.
        {
            let data = &core.borrow().data;
            assert_eq!(data.row_side_gutter_label(0, GridPane::SplitLeft).as_deref(), Some("1"));
            assert_eq!(data.row_side_gutter_label(1, GridPane::SplitLeft).as_deref(), Some("2"));
            assert_eq!(data.row_side_gutter_label(2, GridPane::SplitLeft).as_deref(), Some("3"));
            assert_eq!(data.row_side_gutter_label(0, GridPane::SplitRight).as_deref(), Some("1"));
            assert_eq!(data.row_side_gutter_label(1, GridPane::SplitRight), None);
            assert_eq!(data.row_side_gutter_label(2, GridPane::SplitRight).as_deref(), Some("2"));
        }

        // Pane default copy modes project left, right, or merged display values from the same selection.
        assert_eq!(GridPane::Unified.default_copy_mode(), CopyMode::Display);
        assert_eq!(GridPane::SplitLeft.default_copy_mode(), CopyMode::LeftOnly);
        assert_eq!(GridPane::SplitRight.default_copy_mode(), CopyMode::RightOnly);
        core.borrow_mut().selection.select_single(2, 1);
        assert_eq!(
            core.borrow().copy_selected_text(GridPane::Unified.default_copy_mode(), false),
            Some(("old → new".into(), 1))
        );
        assert_eq!(
            core.borrow().copy_selected_text(GridPane::SplitLeft.default_copy_mode(), false),
            Some(("old".into(), 1))
        );
        assert_eq!(
            core.borrow().copy_selected_text(GridPane::SplitRight.default_copy_mode(), false),
            Some(("new".into(), 1))
        );

        // Hiding a column or filtering on shared core immediately updates both split panes.
        assert!(core.borrow_mut().set_column_hidden("VAL", true));
        assert_eq!(split_left.core.borrow().visible_cols, vec![0]);
        assert_eq!(split_right.core.borrow().visible_cols, vec![0]);
        assert_eq!(split_left.core.borrow().data.changed_rows, 0);
        assert_eq!(split_right.core.borrow().data.left_only_rows, 1);
    }

    #[test]
    fn segmented_thumb_rect_interpolates_variable_width_segments() {
        let widths = [60.0_f32, 60.0, 88.0];
        let assert_pair = |actual: (f32, f32), expected: (f32, f32)| {
            assert!((actual.0 - expected.0).abs() < 1e-4, "x: {} != {}", actual.0, expected.0);
            assert!((actual.1 - expected.1).abs() < 1e-4, "w: {} != {}", actual.1, expected.1);
        };

        assert_pair(segmented_thumb_rect(&widths, 2.0, 2.0, 0.0), (2.0, 60.0));
        assert_pair(segmented_thumb_rect(&widths, 2.0, 2.0, 1.0), (64.0, 60.0));
        assert_pair(segmented_thumb_rect(&widths, 2.0, 2.0, 2.0), (126.0, 88.0));
        assert_pair(segmented_thumb_rect(&widths, 2.0, 2.0, 1.5), (95.0, 74.0));
        assert_pair(segmented_thumb_rect(&widths, 2.0, 2.0, -0.25), (2.0, 60.0));
        assert_pair(segmented_thumb_rect(&widths, 2.0, 2.0, 2.5), (126.0, 88.0));
        assert_pair(segmented_thumb_rect(&[], 2.0, 2.0, 0.0), (2.0, 0.0));
    }

    #[test]
    fn soft_dark_theme_uses_softer_charcoal_surfaces() {
        let theme = soft_dark_theme();
        let c = &theme.colors;
        assert_eq!(theme.mode, ThemeMode::Dark);
        assert!(c.background.r > 0.10 && c.background.g > 0.10 && c.background.b > 0.10);
        assert!(
            c.sidebar.b < c.background.b
                && c.background.b < c.card.b
                && c.card.b < c.popover.b
                && c.popover.b < c.accent.b
        );
        assert!(c.foreground.r > 0.85 && c.foreground.r < 0.95);
    }
}
