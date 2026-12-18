//! Dates without a dependency: UTC only, computed from the Unix time.

use std::time::{SystemTime, UNIX_EPOCH};

/// Seconds since 1970-01-01 UTC.
pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// `2026-12-18`
pub fn utc_date(secs: u64) -> String {
    let (year, month, day) = civil_from_days(secs / 86_400);
    format!("{year:04}-{month:02}-{day:02}")
}

/// `2026-12-14T15-30-12Z` (UTC, without `:` so it is a valid file name everywhere).
pub fn utc_timestamp(secs: u64) -> String {
    let rest = secs % 86_400;
    let (h, m, s) = (rest / 3600, rest % 3600 / 60, rest % 60);
    format!("{}T{h:02}-{m:02}-{s:02}Z", utc_date(secs))
}

/// Days since 1970 -> (year, month, day), Howard Hinnant's "civil_from_days" algorithm.
fn civil_from_days(days: u64) -> (i64, i64, i64) {
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_utc_dates() {
        assert_eq!(utc_timestamp(0), "1970-01-01T00-00-00Z");
        assert_eq!(utc_timestamp(1_709_210_096), "2024-02-29T12-34-56Z");
        assert_eq!(utc_date(1_709_210_096), "2024-02-29");
    }
}
