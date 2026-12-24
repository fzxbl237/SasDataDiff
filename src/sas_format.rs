//! Built-in SAS numeric format parser and formatter.
//!
//! Formats numeric SAS values (dates, times, datetimes, fixed/currency/percent/
//! zero-padded/base numbers) according to the format metadata embedded in
//! `.sas7bdat` column headers. Unrecognized or user-defined (`PROC FORMAT`)
//! formats return `None` so callers fall back to raw numeric display.

const SAS_TO_UNIX_DAYS: i64 = 3_653; // 1970-01-01 in SAS days (1960-01-01 = 0)
const MIN_SAS_DATE: i64 = -138_061; // 1582-01-01
const MAX_SAS_DATE: i64 = 6_589_335; // 20000-12-31
const SECONDS_PER_DAY: i64 = 86_400;

const MONTH_ABBR: [&str; 12] = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
];

const MONTH_FULL: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

const WEEKDAY_FULL: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SasFormat {
    /// Uppercase bare format name without trailing dot (empty for plain `w.d`).
    pub name: String,
    /// Format width `w`, or `0` when unspecified.
    pub width: u16,
    /// Decimal digits `d`, or `0` when unspecified.
    pub digits: u16,
}

impl SasFormat {
    /// Constructs a numeric `SasFormat` from `sas7bdat::ColumnMeta` fields.
    ///
    /// Returns `None` for unformatted columns and character formats (`$...`).
    pub fn from_parts(name: Option<&str>, width: u16, digits: u16) -> Option<Self> {
        let name = name
            .unwrap_or_default()
            .trim()
            .trim_end_matches('.')
            .to_ascii_uppercase();
        if name.starts_with('$') {
            return None;
        }
        if name.is_empty() && width == 0 && digits == 0 {
            return None;
        }
        Some(Self {
            name,
            width,
            digits,
        })
    }

    /// Formats the SAS format specification string (e.g. `YYMMDD10.`, `DATE9.`, `8.2`).
    pub fn spec(&self) -> String {
        if self.name.is_empty() {
            if self.digits == 0 {
                format!("{}.", self.width)
            } else {
                format!("{}.{}", self.width, self.digits)
            }
        } else if self.width == 0 {
            format!("{}.", self.name)
        } else if self.digits == 0 {
            format!("{}{}.", self.name, self.width)
        } else {
            format!("{}{}.{}", self.name, self.width, self.digits)
        }
    }

    /// Formats a finite SAS numeric value using recognized built-in SAS formats.
    ///
    /// Returns `None` if the value is non-finite, out of range for the format,
    /// or if the format name is not a recognized built-in SAS numeric format.
    pub fn format_number(&self, value: f64) -> Option<String> {
        if !value.is_finite() {
            return None;
        }
        let name = self.name.as_str();
        let w = self.width;
        let d = self.digits;

        // Date formats
        if let Some(out) = format_date(name, w, value) {
            return Some(out);
        }

        // Time formats
        if let Some(out) = format_time(name, w, d, value) {
            return Some(out);
        }

        // DateTime formats
        if let Some(out) = format_datetime(name, w, d, value) {
            return Some(out);
        }

        // Numeric formats
        format_numeric(name, w, d, value)
    }
}

/// Howard Hinnant's civil-from-days conversion from SAS days (1960-01-01 = 0).
fn civil_from_sas_days(sas_days: i64) -> Option<(i32, u8, u8)> {
    if !(MIN_SAS_DATE..=MAX_SAS_DATE).contains(&sas_days) {
        return None;
    }
    let z = sas_days - SAS_TO_UNIX_DAYS + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let day = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let month = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = y + i64::from(month <= 2);
    Some((year as i32, month as u8, day as u8))
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn day_of_year(year: i32, month: u8, day: u8) -> u16 {
    const CUM: [u16; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let leap = u16::from(month > 2 && is_leap_year(year));
    CUM[(month - 1) as usize] + leap + u16::from(day)
}

/// SAS weekday: 1 = Sunday, 2 = Monday, ..., 6 = Friday (1960-01-01), 7 = Saturday.
fn sas_weekday(sas_days: i64) -> usize {
    (sas_days + 5).rem_euclid(7) as usize + 1
}

fn parse_sep_suffix(suffix: &str, default_sep: Option<char>) -> Option<Option<char>> {
    match suffix {
        "" => Some(default_sep),
        "B" => Some(Some(' ')),
        "C" => Some(Some(':')),
        "D" => Some(Some('-')),
        "N" => Some(None),
        "P" => Some(Some('.')),
        "S" => Some(Some('/')),
        _ => None,
    }
}

fn format_date_parts(sas_days: i64, name: &str, width: u16) -> Option<String> {
    let (year, month, day) = civil_from_sas_days(sas_days)?;
    let yy = year.rem_euclid(100);
    let m_idx = (month - 1) as usize;

    match name {
        "DATE" => {
            let w = if width == 0 { 7 } else { width };
            if w >= 11 {
                Some(format!("{day:02}-{}-{year:04}", MONTH_ABBR[m_idx]))
            } else if w >= 9 {
                Some(format!("{day:02}{}{year:04}", MONTH_ABBR[m_idx]))
            } else if w >= 7 {
                Some(format!("{day:02}{}{yy:02}", MONTH_ABBR[m_idx]))
            } else {
                Some(format!("{day:02}{}", MONTH_ABBR[m_idx]))
            }
        }
        "E8601DA" | "IS8601DA" => Some(format!("{year:04}-{month:02}-{day:02}")),
        "B8601DA" => Some(format!("{year:04}{month:02}{day:02}")),
        "YEAR" => Some(format!("{year:04}")),
        "MONTH" => Some(month.to_string()),
        "DAY" => Some(day.to_string()),
        "MONNAME" => {
            let full = MONTH_FULL[m_idx];
            if width == 0 || usize::from(width) >= full.len() {
                Some(full.to_owned())
            } else {
                Some(full[..usize::from(width)].to_owned())
            }
        }
        "MONYY" => {
            let w = if width == 0 { 5 } else { width };
            if w >= 7 {
                Some(format!("{}{year:04}", MONTH_ABBR[m_idx]))
            } else {
                Some(format!("{}{yy:02}", MONTH_ABBR[m_idx]))
            }
        }
        "YYMON" => Some(format!("{year:04}{}", MONTH_ABBR[m_idx])),
        "QTR" => Some(((month - 1) / 3 + 1).to_string()),
        "QTRR" => {
            const ROMAN_Q: [&str; 4] = ["I", "II", "III", "IV"];
            Some(ROMAN_Q[((month - 1) / 3) as usize].to_owned())
        }
        "YYQ" => {
            let q = (month - 1) / 3 + 1;
            let w = if width == 0 { 6 } else { width };
            if w >= 6 {
                Some(format!("{year:04}Q{q}"))
            } else {
                Some(format!("{yy:02}Q{q}"))
            }
        }
        "WEEKDAY" => Some(sas_weekday(sas_days).to_string()),
        "DOWNAME" => {
            let full = WEEKDAY_FULL[sas_weekday(sas_days) - 1];
            if width == 0 || usize::from(width) >= full.len() {
                Some(full.to_owned())
            } else {
                Some(full[..usize::from(width)].to_owned())
            }
        }
        "WORDDATE" => {
            let w = if width == 0 { 18 } else { width };
            let m = MONTH_FULL[m_idx];
            if w >= 18 {
                Some(format!("{m} {day}, {year:04}"))
            } else if w >= 12 {
                Some(format!("{} {day}, {year:04}", &m[..3]))
            } else {
                Some(format!("{} {day}", &m[..3]))
            }
        }
        "WEEKDATE" => {
            let dow = WEEKDAY_FULL[sas_weekday(sas_days) - 1];
            let m = MONTH_FULL[m_idx];
            let w = if width == 0 { 29 } else { width };
            if w >= 29 {
                Some(format!("{dow}, {m} {day}, {year:04}"))
            } else if w >= 17 {
                Some(format!("{}, {} {day}, {year:04}", &dow[..3], &m[..3]))
            } else {
                Some(dow[..3.min(usize::from(w))].to_owned())
            }
        }
        "JULIAN" => {
            let doy = day_of_year(year, month, day);
            let w = if width == 0 { 5 } else { width };
            if w >= 7 {
                Some(format!("{year:04}{doy:03}"))
            } else {
                Some(format!("{yy:02}{doy:03}"))
            }
        }
        _ => {
            if let Some(rest) = name.strip_prefix("YYMMDD")
                && let Some(sep) = parse_sep_suffix(rest, Some('-'))
            {
                let w = if width == 0 { 8 } else { width };
                return Some(match sep {
                    None => {
                        if w >= 8 {
                            format!("{year:04}{month:02}{day:02}")
                        } else if w >= 6 {
                            format!("{yy:02}{month:02}{day:02}")
                        } else {
                            format!("{yy:02}{month:02}")
                        }
                    }
                    Some(s) => {
                        if w >= 10 {
                            format!("{year:04}{s}{month:02}{s}{day:02}")
                        } else if w >= 8 {
                            format!("{yy:02}{s}{month:02}{s}{day:02}")
                        } else if w >= 6 {
                            format!("{yy:02}{month:02}{day:02}")
                        } else {
                            format!("{yy:02}{month:02}")
                        }
                    }
                });
            }
            if let Some(rest) = name.strip_prefix("MMDDYY")
                && let Some(sep) = parse_sep_suffix(rest, Some('/'))
            {
                let w = if width == 0 { 8 } else { width };
                return Some(match sep {
                    None => {
                        if w >= 8 {
                            format!("{month:02}{day:02}{year:04}")
                        } else {
                            format!("{month:02}{day:02}{yy:02}")
                        }
                    }
                    Some(s) => {
                        if w >= 10 {
                            format!("{month:02}{s}{day:02}{s}{year:04}")
                        } else if w >= 8 {
                            format!("{month:02}{s}{day:02}{s}{yy:02}")
                        } else {
                            format!("{month:02}{day:02}{yy:02}")
                        }
                    }
                });
            }
            if let Some(rest) = name.strip_prefix("DDMMYY")
                && let Some(sep) = parse_sep_suffix(rest, Some('/'))
            {
                let w = if width == 0 { 8 } else { width };
                return Some(match sep {
                    None => {
                        if w >= 8 {
                            format!("{day:02}{month:02}{year:04}")
                        } else {
                            format!("{day:02}{month:02}{yy:02}")
                        }
                    }
                    Some(s) => {
                        if w >= 10 {
                            format!("{day:02}{s}{month:02}{s}{year:04}")
                        } else if w >= 8 {
                            format!("{day:02}{s}{month:02}{s}{yy:02}")
                        } else {
                            format!("{day:02}{month:02}{yy:02}")
                        }
                    }
                });
            }
            if let Some(rest) = name.strip_prefix("YYMM")
                && let Some(sep) = parse_sep_suffix(rest, Some('M'))
            {
                let w = if width == 0 { 7 } else { width };
                return Some(match sep {
                    None => {
                        if w >= 6 {
                            format!("{year:04}{month:02}")
                        } else {
                            format!("{yy:02}{month:02}")
                        }
                    }
                    Some(s) => {
                        if w >= 7 {
                            format!("{year:04}{s}{month:02}")
                        } else {
                            format!("{yy:02}{s}{month:02}")
                        }
                    }
                });
            }
            if let Some(rest) = name.strip_prefix("MMYY")
                && let Some(sep) = parse_sep_suffix(rest, Some('M'))
            {
                let w = if width == 0 { 7 } else { width };
                return Some(match sep {
                    None => {
                        if w >= 6 {
                            format!("{month:02}{year:04}")
                        } else {
                            format!("{month:02}{yy:02}")
                        }
                    }
                    Some(s) => {
                        if w >= 7 {
                            format!("{month:02}{s}{year:04}")
                        } else {
                            format!("{month:02}{s}{yy:02}")
                        }
                    }
                });
            }
            None
        }
    }
}

fn format_date(name: &str, width: u16, value: f64) -> Option<String> {
    if value.abs() > (MAX_SAS_DATE as f64) {
        return None;
    }
    let sas_days = value.trunc() as i64;
    format_date_parts(sas_days, name, width)
}

/// Splits non-negative seconds rounded to `digits` fractional places into
/// `(whole_seconds, frac_units)`.
fn split_rounded_seconds(abs_secs: f64, digits: u16) -> Option<(u64, u64)> {
    if !abs_secs.is_finite() || abs_secs < 0.0 || abs_secs > 1e15 {
        return None;
    }
    let d = digits.min(6) as u32;
    let scale = 10_u64.pow(d);
    let total_units = (abs_secs * (scale as f64)).round() as u64;
    Some((total_units / scale, total_units % scale))
}

fn format_time(name: &str, width: u16, digits: u16, value: f64) -> Option<String> {
    match name {
        "TIME" => {
            let w = if width == 0 { 8 } else { width };
            let neg = value < 0.0;
            let abs_val = value.abs();
            let sign = if neg && abs_val >= 0.5_f64.powi(20) { "-" } else { "" };
            let show_seconds = w >= 8 || digits > 0;
            if show_seconds {
                let (whole, frac) = split_rounded_seconds(abs_val, digits)?;
                let hours = whole / 3600;
                let mins = (whole % 3600) / 60;
                let secs = whole % 60;
                let d = digits.min(6) as usize;
                if d > 0 {
                    Some(format!("{sign}{hours}:{mins:02}:{secs:02}.{frac:0d$}"))
                } else {
                    Some(format!("{sign}{hours}:{mins:02}:{secs:02}"))
                }
            } else {
                let total_mins = (abs_val / 60.0).round() as u64;
                let hours = total_mins / 60;
                let mins = total_mins % 60;
                Some(format!("{sign}{hours}:{mins:02}"))
            }
        }
        "TOD" => {
            let w = if width == 0 { 8 } else { width };
            let wrapped = value.rem_euclid(SECONDS_PER_DAY as f64);
            let show_seconds = w >= 8 || digits > 0;
            if show_seconds {
                let (mut whole, frac) = split_rounded_seconds(wrapped, digits)?;
                whole %= SECONDS_PER_DAY as u64;
                let hours = whole / 3600;
                let mins = (whole % 3600) / 60;
                let secs = whole % 60;
                let d = digits.min(6) as usize;
                if d > 0 {
                    Some(format!("{hours:02}:{mins:02}:{secs:02}.{frac:0d$}"))
                } else {
                    Some(format!("{hours:02}:{mins:02}:{secs:02}"))
                }
            } else {
                let total_mins = ((wrapped / 60.0).round() as u64) % 1440;
                let hours = total_mins / 60;
                let mins = total_mins % 60;
                Some(format!("{hours:02}:{mins:02}"))
            }
        }
        "E8601TM" | "IS8601TM" => {
            let w = if width == 0 { 8 } else { width };
            let wrapped = value.rem_euclid(SECONDS_PER_DAY as f64);
            let show_seconds = w >= 8 || digits > 0;
            if show_seconds {
                let (mut whole, frac) = split_rounded_seconds(wrapped, digits)?;
                whole %= SECONDS_PER_DAY as u64;
                let hours = whole / 3600;
                let mins = (whole % 3600) / 60;
                let secs = whole % 60;
                let d = digits.min(6) as usize;
                if d > 0 {
                    Some(format!("{hours:02}:{mins:02}:{secs:02}.{frac:0d$}"))
                } else {
                    Some(format!("{hours:02}:{mins:02}:{secs:02}"))
                }
            } else {
                let total_mins = ((wrapped / 60.0).round() as u64) % 1440;
                let hours = total_mins / 60;
                let mins = total_mins % 60;
                Some(format!("{hours:02}:{mins:02}"))
            }
        }
        "B8601TM" => {
            let wrapped = value.rem_euclid(SECONDS_PER_DAY as f64);
            let (mut whole, frac) = split_rounded_seconds(wrapped, digits)?;
            whole %= SECONDS_PER_DAY as u64;
            let hours = whole / 3600;
            let mins = (whole % 3600) / 60;
            let secs = whole % 60;
            let d = digits.min(6) as usize;
            if d > 0 {
                Some(format!("{hours:02}{mins:02}{secs:02}.{frac:0d$}"))
            } else {
                Some(format!("{hours:02}{mins:02}{secs:02}"))
            }
        }
        "HHMM" => {
            let neg = value < 0.0;
            let sign = if neg && value.abs() >= 1e-9 { "-" } else { "" };
            let mins_total = value.abs() / 60.0;
            if digits > 0 {
                let d = digits.min(6) as u32;
                let scale = 10_u64.pow(d);
                let total_units = (mins_total * (scale as f64)).round() as u64;
                let whole_mins = total_units / scale;
                let frac = total_units % scale;
                let hours = whole_mins / 60;
                let mins = whole_mins % 60;
                let d = d as usize;
                Some(format!("{sign}{hours}:{mins:02}.{frac:0d$}"))
            } else {
                let whole_mins = mins_total.round() as u64;
                let hours = whole_mins / 60;
                let mins = whole_mins % 60;
                Some(format!("{sign}{hours}:{mins:02}"))
            }
        }
        "MMSS" => {
            let neg = value < 0.0;
            let sign = if neg && value.abs() >= 1e-9 { "-" } else { "" };
            let (whole, frac) = split_rounded_seconds(value.abs(), digits)?;
            let mins = whole / 60;
            let secs = whole % 60;
            let d = digits.min(6) as usize;
            if d > 0 {
                Some(format!("{sign}{mins}:{secs:02}.{frac:0d$}"))
            } else {
                Some(format!("{sign}{mins}:{secs:02}"))
            }
        }
        "HOUR" => {
            let hours = value / 3600.0;
            let d = digits.min(6) as usize;
            Some(normalize_neg_zero(format!("{hours:.d$}")))
        }
        "TIMEAMPM" => {
            let w = if width == 0 { 11 } else { width };
            let wrapped = value.rem_euclid(SECONDS_PER_DAY as f64);
            let show_seconds = w >= 11 || digits > 0;
            let (mut whole, frac) = if show_seconds {
                split_rounded_seconds(wrapped, digits)?
            } else {
                (((wrapped / 60.0).round() as u64) * 60, 0)
            };
            whole %= SECONDS_PER_DAY as u64;
            let hour24 = whole / 3600;
            let mins = (whole % 3600) / 60;
            let secs = whole % 60;
            let (hour12, ampm) = match hour24 {
                0 => (12, "AM"),
                1..=11 => (hour24, "AM"),
                12 => (12, "PM"),
                _ => (hour24 - 12, "PM"),
            };
            let d = digits.min(6) as usize;
            if show_seconds {
                if d > 0 {
                    Some(format!("{hour12}:{mins:02}:{secs:02}.{frac:0d$} {ampm}"))
                } else {
                    Some(format!("{hour12}:{mins:02}:{secs:02} {ampm}"))
                }
            } else {
                Some(format!("{hour12}:{mins:02} {ampm}"))
            }
        }
        _ => None,
    }
}

fn split_datetime(value: f64, digits: u16) -> Option<(i64, u32, u32, u32, u64)> {
    let max_secs = (MAX_SAS_DATE as f64) * (SECONDS_PER_DAY as f64);
    let min_secs = (MIN_SAS_DATE as f64) * (SECONDS_PER_DAY as f64);
    if !value.is_finite() || value < min_secs || value > max_secs {
        return None;
    }
    let d = digits.min(6) as u32;
    let scale = 10_i64.pow(d);
    let rounded_units = (value * (scale as f64)).round() as i64;
    let total_secs = rounded_units.div_euclid(scale);
    let frac = rounded_units.rem_euclid(scale) as u64;
    let sas_days = total_secs.div_euclid(SECONDS_PER_DAY);
    let sec_of_day = total_secs.rem_euclid(SECONDS_PER_DAY) as u32;
    let hour = sec_of_day / 3600;
    let min = (sec_of_day % 3600) / 60;
    let sec = sec_of_day % 60;
    Some((sas_days, hour, min, sec, frac))
}

fn format_datetime(name: &str, width: u16, digits: u16, value: f64) -> Option<String> {
    match name {
        "DATETIME" => {
            let w = if width == 0 { 16 } else { width };
            let (sas_days, hour, min, sec, frac) = split_datetime(value, digits)?;
            let (year, month, day) = civil_from_sas_days(sas_days)?;
            let yy = year.rem_euclid(100);
            let mon = MONTH_ABBR[(month - 1) as usize];
            let d = digits.min(6) as usize;
            if w < 13 {
                Some(format!("{day:02}{mon}{yy:02}"))
            } else if w < 16 {
                Some(format!("{day:02}{mon}{yy:02}:{hour:02}:{min:02}"))
            } else if w < 18 {
                if d > 0 {
                    Some(format!("{day:02}{mon}{yy:02}:{hour:02}:{min:02}:{sec:02}.{frac:0d$}"))
                } else {
                    Some(format!("{day:02}{mon}{yy:02}:{hour:02}:{min:02}:{sec:02}"))
                }
            } else if d > 0 {
                Some(format!("{day:02}{mon}{year:04}:{hour:02}:{min:02}:{sec:02}.{frac:0d$}"))
            } else {
                Some(format!("{day:02}{mon}{year:04}:{hour:02}:{min:02}:{sec:02}"))
            }
        }
        "E8601DT" | "IS8601DT" => {
            let w = if width == 0 { 19 } else { width };
            let (sas_days, hour, min, sec, frac) = split_datetime(value, digits)?;
            let (year, month, day) = civil_from_sas_days(sas_days)?;
            let d = digits.min(6) as usize;
            if w <= 16 && d == 0 {
                Some(format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}"))
            } else if d > 0 {
                Some(format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{frac:0d$}"))
            } else {
                Some(format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}"))
            }
        }
        "B8601DT" => {
            let (sas_days, hour, min, sec, frac) = split_datetime(value, digits)?;
            let (year, month, day) = civil_from_sas_days(sas_days)?;
            let d = digits.min(6) as usize;
            if d > 0 {
                Some(format!("{year:04}{month:02}{day:02}T{hour:02}{min:02}{sec:02}.{frac:0d$}"))
            } else {
                Some(format!("{year:04}{month:02}{day:02}T{hour:02}{min:02}{sec:02}"))
            }
        }
        "DTDATE" => {
            let (sas_days, _, _, _, _) = split_datetime(value, 0)?;
            format_date_parts(sas_days, "DATE", width)
        }
        "DTMONYY" => {
            let (sas_days, _, _, _, _) = split_datetime(value, 0)?;
            format_date_parts(sas_days, "MONYY", width)
        }
        "DTYEAR" => {
            let (sas_days, _, _, _, _) = split_datetime(value, 0)?;
            format_date_parts(sas_days, "YEAR", width)
        }
        "MDYAMPM" => {
            let w = if width == 0 { 19 } else { width };
            let (sas_days, hour24, min, sec, frac) = split_datetime(value, digits)?;
            let (year, month, day) = civil_from_sas_days(sas_days)?;
            let (hour12, ampm) = match hour24 {
                0 => (12, "AM"),
                1..=11 => (hour24, "AM"),
                12 => (12, "PM"),
                _ => (hour24 - 12, "PM"),
            };
            let d = digits.min(6) as usize;
            if w >= 22 || d > 0 {
                if d > 0 {
                    Some(format!("{month}/{day}/{year:04} {hour12}:{min:02}:{sec:02}.{frac:0d$} {ampm}"))
                } else {
                    Some(format!("{month}/{day}/{year:04} {hour12}:{min:02}:{sec:02} {ampm}"))
                }
            } else {
                Some(format!("{month}/{day}/{year:04} {hour12}:{min:02} {ampm}"))
            }
        }
        _ => None,
    }
}

fn normalize_neg_zero(mut s: String) -> String {
    if let Some(rest) = s.strip_prefix('-')
        && rest.bytes().all(|b| b == b'0' || b == b'.' || b == b',' || b == b' ')
    {
        s.remove(0);
    }
    s
}

fn format_grouped(value: f64, digits: u16, group_sep: char, dec_sep: char) -> String {
    let d = digits.min(12) as usize;
    let formatted = normalize_neg_zero(format!("{value:.d$}"));
    let (neg, rest) = match formatted.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, formatted.as_str()),
    };
    let (int_part, frac_part) = match rest.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (rest, None),
    };
    let mut grouped = String::with_capacity(formatted.len() + int_part.len() / 3);
    if neg {
        grouped.push('-');
    }
    let len = int_part.len();
    for (idx, ch) in int_part.chars().enumerate() {
        if idx > 0 && (len - idx) % 3 == 0 {
            grouped.push(group_sep);
        }
        grouped.push(ch);
    }
    if let Some(frac) = frac_part {
        grouped.push(dec_sep);
        grouped.push_str(frac);
    }
    grouped
}

fn format_best(value: f64, width: u16) -> String {
    let w = if width == 0 { 12 } else { usize::from(width) };
    let plain = normalize_neg_zero(value.to_string());
    if plain.len() <= w {
        return plain;
    }
    // Try rounding fractional places to fit width if integer part fits.
    let abs = value.abs();
    if abs < 10_f64.powi(w.min(15) as i32) && (abs == 0.0 || abs >= 1e-4) {
        let int_str = normalize_neg_zero(format!("{:.0}", value.trunc()));
        if int_str.len() < w {
            let max_dec = w.saturating_sub(int_str.len() + 1).min(12);
            let rounded = normalize_neg_zero(format!("{value:.max_dec$}"));
            let trimmed = if rounded.contains('.') {
                rounded
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_owned()
            } else {
                rounded
            };
            if trimmed.len() <= w {
                return trimmed;
            }
        }
    }
    let sig = w.saturating_sub(7).min(10);
    format!("{value:.sig$E}")
}

fn to_roman(mut n: u32) -> Option<String> {
    if n == 0 || n >= 4000 {
        return None;
    }
    const TABLE: [(u32, &str); 13] = [
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ];
    let mut out = String::new();
    for (val, sym) in TABLE {
        while n >= val {
            out.push_str(sym);
            n -= val;
        }
    }
    Some(out)
}

fn format_numeric(name: &str, width: u16, digits: u16, value: f64) -> Option<String> {
    match name {
        "" | "F" | "D" => {
            let d = digits.min(12) as usize;
            Some(normalize_neg_zero(format!("{value:.d$}")))
        }
        "BEST" | "BESTD" => Some(format_best(value, width)),
        "Z" | "ZW" => {
            let w = if width == 0 { 1 } else { usize::from(width) };
            let d = digits.min(12) as usize;
            let raw = normalize_neg_zero(format!("{value:.d$}"));
            let (neg, body) = match raw.strip_prefix('-') {
                Some(r) => (true, r),
                None => (false, raw.as_str()),
            };
            let target = if neg { w.saturating_sub(1) } else { w };
            let zeros = target.saturating_sub(body.len());
            let mut out = String::with_capacity(w.max(raw.len()));
            if neg {
                out.push('-');
            }
            for _ in 0..zeros {
                out.push('0');
            }
            out.push_str(body);
            Some(out)
        }
        "COMMA" => Some(format_grouped(value, digits, ',', '.')),
        "COMMAX" => Some(format_grouped(value, digits, '.', ',')),
        "DOLLAR" => {
            let grouped = format_grouped(value, digits, ',', '.');
            if let Some(rest) = grouped.strip_prefix('-') {
                Some(format!("-${rest}"))
            } else {
                Some(format!("${grouped}"))
            }
        }
        "DOLLARX" => {
            let grouped = format_grouped(value, digits, '.', ',');
            if let Some(rest) = grouped.strip_prefix('-') {
                Some(format!("-${rest}"))
            } else {
                Some(format!("${grouped}"))
            }
        }
        "PERCENT" => {
            let d = digits.min(12) as usize;
            let pct = normalize_neg_zero(format!("{:.d$}", value * 100.0));
            if let Some(rest) = pct.strip_prefix('-') {
                Some(format!("({rest}%)"))
            } else {
                Some(format!("{pct}%"))
            }
        }
        "PERCENTN" => {
            let d = digits.min(12) as usize;
            let pct = normalize_neg_zero(format!("{:.d$}", value * 100.0));
            Some(format!("{pct}%"))
        }
        "E" => {
            let w = if width == 0 { 12 } else { usize::from(width) };
            let dec = if digits > 0 {
                digits.min(12) as usize
            } else {
                w.saturating_sub(7).min(10)
            };
            Some(format!("{value:.dec$E}"))
        }
        "HEX" => {
            let int = value.trunc();
            if int < 0.0 || int > (u64::MAX as f64) {
                return None;
            }
            let w = if width == 0 { 8 } else { usize::from(width) };
            Some(format!("{:0w$X}", int as u64))
        }
        "BINARY" => {
            let int = value.trunc();
            if int < 0.0 || int > (u64::MAX as f64) {
                return None;
            }
            let w = if width == 0 { 8 } else { usize::from(width) };
            Some(format!("{:0w$b}", int as u64))
        }
        "OCTAL" => {
            let int = value.trunc();
            if int < 0.0 || int > (u64::MAX as f64) {
                return None;
            }
            let w = if width == 0 { 3 } else { usize::from(width) };
            Some(format!("{:0w$o}", int as u64))
        }
        "ROMAN" => {
            let int = value.trunc();
            if int < 1.0 || int >= 4000.0 {
                return None;
            }
            to_roman(int as u32)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt(name: &str, width: u16, digits: u16) -> SasFormat {
        SasFormat::from_parts(Some(name), width, digits).unwrap()
    }

    #[test]
    fn parses_format_specs_and_skips_unformatted_or_char_formats() {
        assert_eq!(SasFormat::from_parts(None, 0, 0), None);
        assert_eq!(SasFormat::from_parts(Some(""), 0, 0), None);
        assert_eq!(SasFormat::from_parts(Some("$20"), 20, 0), None);
        assert_eq!(fmt("yymmdd", 10, 0).spec(), "YYMMDD10.");
        assert_eq!(fmt("date", 9, 0).spec(), "DATE9.");
        assert_eq!(fmt("datetime", 22, 3).spec(), "DATETIME22.3");
        assert_eq!(SasFormat::from_parts(None, 8, 2).unwrap().spec(), "8.2");
    }

    #[test]
    fn formats_builtin_sas_date_formats() {
        // 1960-01-01 = 0, 1959-12-31 = -1, 2000-02-29 = 14669, 2025-01-15 = 23756
        assert_eq!(fmt("YYMMDD", 10, 0).format_number(0.0).as_deref(), Some("1960-01-01"));
        assert_eq!(fmt("YYMMDD", 10, 0).format_number(-1.0).as_deref(), Some("1959-12-31"));
        assert_eq!(fmt("YYMMDD", 10, 0).format_number(14669.0).as_deref(), Some("2000-02-29"));
        assert_eq!(fmt("YYMMDD", 10, 0).format_number(23756.0).as_deref(), Some("2025-01-15"));
        assert_eq!(fmt("YYMMDD", 8, 0).format_number(23756.0).as_deref(), Some("25-01-15"));
        assert_eq!(fmt("YYMMDDN", 8, 0).format_number(23756.0).as_deref(), Some("20250115"));
        assert_eq!(fmt("YYMMDDS", 10, 0).format_number(23756.0).as_deref(), Some("2025/01/15"));
        assert_eq!(fmt("DATE", 9, 0).format_number(23756.0).as_deref(), Some("15JAN2025"));
        assert_eq!(fmt("DATE", 7, 0).format_number(23756.0).as_deref(), Some("15JAN25"));
        assert_eq!(fmt("DATE", 11, 0).format_number(23756.0).as_deref(), Some("15-JAN-2025"));
        assert_eq!(fmt("MMDDYY", 10, 0).format_number(23756.0).as_deref(), Some("01/15/2025"));
        assert_eq!(fmt("DDMMYY", 10, 0).format_number(23756.0).as_deref(), Some("15/01/2025"));
        assert_eq!(fmt("E8601DA", 10, 0).format_number(23756.0).as_deref(), Some("2025-01-15"));
        assert_eq!(fmt("B8601DA", 8, 0).format_number(23756.0).as_deref(), Some("20250115"));
        assert_eq!(fmt("MONYY", 7, 0).format_number(23756.0).as_deref(), Some("JAN2025"));
        assert_eq!(fmt("YYQ", 6, 0).format_number(23756.0).as_deref(), Some("2025Q1"));
        assert_eq!(fmt("WORDDATE", 18, 0).format_number(23756.0).as_deref(), Some("January 15, 2025"));
        assert_eq!(fmt("WEEKDAY", 1, 0).format_number(0.0).as_deref(), Some("6")); // 1960-01-01 Friday
    }

    #[test]
    fn formats_builtin_sas_time_formats() {
        let secs = 9.0 * 3600.0 + 5.0 * 60.0 + 7.25;
        assert_eq!(fmt("TIME", 5, 0).format_number(secs).as_deref(), Some("9:05"));
        assert_eq!(fmt("TIME", 8, 0).format_number(secs).as_deref(), Some("9:05:07"));
        assert_eq!(fmt("TIME", 11, 2).format_number(secs).as_deref(), Some("9:05:07.25"));
        assert_eq!(fmt("TIME", 8, 0).format_number(25.0 * 3600.0).as_deref(), Some("25:00:00"));
        assert_eq!(fmt("TIME", 5, 0).format_number(-90.0 * 60.0).as_deref(), Some("-1:30"));
        assert_eq!(fmt("TOD", 8, 0).format_number(secs).as_deref(), Some("09:05:07"));
        assert_eq!(fmt("TOD", 5, 0).format_number(secs).as_deref(), Some("09:05"));
        assert_eq!(fmt("TOD", 8, 0).format_number(25.0 * 3600.0).as_deref(), Some("01:00:00"));
        assert_eq!(fmt("HHMM", 5, 0).format_number(secs).as_deref(), Some("9:05"));
        assert_eq!(fmt("MMSS", 5, 0).format_number(125.0).as_deref(), Some("2:05"));
        assert_eq!(fmt("TIMEAMPM", 11, 0).format_number(13.0 * 3600.0 + 5.0 * 60.0).as_deref(), Some("1:05:00 PM"));
        assert_eq!(fmt("E8601TM", 8, 0).format_number(secs).as_deref(), Some("09:05:07"));
    }

    #[test]
    fn formats_builtin_sas_datetime_formats() {
        let dt = 23756.0 * 86400.0 + 14.0 * 3600.0 + 30.0 * 60.0 + 5.125;
        assert_eq!(fmt("DATETIME", 16, 0).format_number(dt).as_deref(), Some("15JAN25:14:30:05"));
        assert_eq!(fmt("DATETIME", 19, 0).format_number(dt).as_deref(), Some("15JAN2025:14:30:05"));
        assert_eq!(fmt("DATETIME", 23, 3).format_number(dt).as_deref(), Some("15JAN2025:14:30:05.125"));
        assert_eq!(fmt("E8601DT", 19, 0).format_number(dt).as_deref(), Some("2025-01-15T14:30:05"));
        assert_eq!(fmt("E8601DT", 23, 3).format_number(dt).as_deref(), Some("2025-01-15T14:30:05.125"));
        assert_eq!(fmt("B8601DT", 15, 0).format_number(dt).as_deref(), Some("20250115T143005"));
        assert_eq!(fmt("DTDATE", 9, 0).format_number(dt).as_deref(), Some("15JAN2025"));

        // Sub-second rounding rollover across midnight (2025-01-15 23:59:59.9 -> 2025-01-16 00:00:00)
        let rollover = 23756.0 * 86400.0 + 86399.9;
        assert_eq!(fmt("E8601DT", 19, 0).format_number(rollover).as_deref(), Some("2025-01-16T00:00:00"));
    }

    #[test]
    fn formats_builtin_sas_numeric_formats_and_ignores_unknown() {
        assert_eq!(SasFormat::from_parts(None, 8, 2).unwrap().format_number(3.5).as_deref(), Some("3.50"));
        assert_eq!(fmt("F", 6, 1).format_number(-0.001).as_deref(), Some("0.0"));
        assert_eq!(fmt("Z", 5, 0).format_number(42.0).as_deref(), Some("00042"));
        assert_eq!(fmt("Z", 6, 2).format_number(3.5).as_deref(), Some("003.50"));
        assert_eq!(fmt("COMMA", 12, 2).format_number(1234567.8).as_deref(), Some("1,234,567.80"));
        assert_eq!(fmt("DOLLAR", 10, 2).format_number(-1234.5).as_deref(), Some("-$1,234.50"));
        assert_eq!(fmt("PERCENT", 8, 1).format_number(0.125).as_deref(), Some("12.5%"));
        assert_eq!(fmt("PERCENT", 8, 1).format_number(-0.125).as_deref(), Some("(12.5%)"));
        assert_eq!(fmt("PERCENTN", 8, 1).format_number(-0.125).as_deref(), Some("-12.5%"));
        assert_eq!(fmt("BEST", 12, 0).format_number(3.25).as_deref(), Some("3.25"));
        assert_eq!(fmt("HEX", 4, 0).format_number(255.0).as_deref(), Some("00FF"));
        assert_eq!(fmt("CUSTOMFMT", 8, 0).format_number(1.0), None);
    }
}
