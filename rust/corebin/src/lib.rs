//! Strict reader for the **corebin v1** prepared-record format (core-eval
//! contract C2, TODO section 14).  Pure Rust, zero dependencies, CPU-only.
//!
//! Byte layout (little-endian), identical to the Python reference writer in
//! `src/flash_core_eval/data.py`:
//!
//! ```text
//! header (48 bytes):
//!   0   8   magic = b"COREBIN\0"
//!   8   u32 format_version = 1
//!   12  u32 n_rows
//!   16  u32 n_strings
//!   20  u32 reserved = 0
//!   24  u64 total_tokens
//!   32  u64 strings_bytes
//!   40  u64 total_size       (exact file size incl. header + 32-byte trailer)
//! token_ids       i32 * total_tokens
//! row_offsets     i64 * (n_rows + 1)     # [0]=0, monotonic, last=total_tokens
//! row_qid         i32 * n_rows           # string-table index
//! row_task        i32 * n_rows
//! row_score_start i32 * n_rows
//! row_score_end   i32 * n_rows
//! row_gold        i32 * n_rows           # -1 for lm rows
//! row_cropped     u8  * n_rows           # 0/1
//! string_offsets  i64 * (n_strings + 1)  # [0]=0, monotonic, last=strings_bytes
//! strings         u8  * strings_bytes    # utf-8
//! trailer         32 bytes sha256 of all preceding bytes
//! ```
//!
//! Semantics: the predictor of token `i` is `i - 1`, so `score_start >= 1` is
//! enforced; an empty span (`score_start == score_end`) is explicitly
//! unscorable (e.g. cropped away).  Rows of one `question_id` are contiguous
//! and `option` is the index within that group (original answer order).

pub mod sha256;

use std::fmt;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"COREBIN\x00";
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 48;
pub const TRAILER_SIZE: usize = 32;
pub const CONTENT_DIGEST_ID: &[u8] = b"corebin-content/1";

/// Errors raised on malformed / incomplete / tampered corebin input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorebinError {
    TooSmall(usize),
    BadMagic,
    BadVersion(u32),
    BadReserved(u32),
    SizeMismatch { header: u64, actual: usize },
    Integrity,
    InconsistentCounts { expected: u64, header: u64 },
    BadRowOffsets,
    BadStringOffsets,
    BadUtf8,
    EmptyString,
    EmptyRow(usize),
    BadSpan { row: usize, start: i32, end: i32, len: usize },
    BadGold { row: usize, gold: i32 },
    BadCropped { row: usize, value: u8 },
    StringIndexOutOfBounds { row: usize, qid: i32, task: i32, n_strings: u32 },
    NegativeToken { row: usize, token: i32 },
    NonContiguousQuestion { row: usize, qid_index: i32 },
    Io(String),
}

impl fmt::Display for CorebinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CorebinError::TooSmall(n) => write!(f, "corebin too small: {} bytes", n),
            CorebinError::BadMagic => write!(f, "bad magic"),
            CorebinError::BadVersion(v) => write!(f, "unsupported corebin version {}", v),
            CorebinError::BadReserved(r) => write!(f, "reserved header field must be 0, got {}", r),
            CorebinError::SizeMismatch { header, actual } => write!(
                f,
                "size mismatch: header total_size {} != file size {} (truncated/incomplete?)",
                header, actual
            ),
            CorebinError::Integrity => write!(f, "integrity check failed: sha256 trailer mismatch"),
            CorebinError::InconsistentCounts { expected, header } => write!(
                f,
                "inconsistent header counts: sections need {} bytes, header says {}",
                expected, header
            ),
            CorebinError::BadRowOffsets => write!(f, "row_offsets invalid (must start at 0, be monotonic, end at total_tokens)"),
            CorebinError::BadStringOffsets => write!(f, "string_offsets invalid"),
            CorebinError::BadUtf8 => write!(f, "string table is not valid utf-8"),
            CorebinError::EmptyString => write!(f, "string table contains an empty string"),
            CorebinError::EmptyRow(i) => write!(f, "row {} is empty", i),
            CorebinError::BadSpan { row, start, end, len } => write!(
                f,
                "row {}: invalid score span [{}, {}) for length {} (need 1 <= start <= end <= len)",
                row, start, end, len
            ),
            CorebinError::BadGold { row, gold } => write!(f, "row {}: gold {} < -1", row, gold),
            CorebinError::BadCropped { row, value } => write!(f, "row {}: cropped must be 0/1, got {}", row, value),
            CorebinError::StringIndexOutOfBounds { row, qid, task, n_strings } => write!(
                f,
                "row {}: string index out of bounds (qid={}, task={}, n_strings={})",
                row, qid, task, n_strings
            ),
            CorebinError::NegativeToken { row, token } => write!(f, "row {}: negative token id {}", row, token),
            CorebinError::NonContiguousQuestion { row, qid_index } => write!(
                f,
                "row {}: question_id string index {} is non-contiguous (answer order broken)",
                row, qid_index
            ),
            CorebinError::Io(m) => write!(f, "io error: {}", m),
        }
    }
}

impl std::error::Error for CorebinError {}

impl From<std::io::Error> for CorebinError {
    fn from(e: std::io::Error) -> Self {
        CorebinError::Io(e.to_string())
    }
}

/// Decoded, fully validated corebin v1 content.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub n_rows: u32,
    pub n_strings: u32,
    pub total_tokens: u64,
    pub strings_bytes: u64,
    pub token_ids: Vec<i32>,
    pub row_offsets: Vec<i64>,
    pub qid_idx: Vec<i32>,
    pub task_idx: Vec<i32>,
    pub score_start: Vec<i32>,
    pub score_end: Vec<i32>,
    pub gold: Vec<i32>,
    pub cropped: Vec<u8>,
    pub string_offsets: Vec<i64>,
    pub strings_raw: Vec<u8>,
    pub strings: Vec<String>,
    /// decoded per-row question_id (string table lookup)
    pub question_ids: Vec<String>,
    /// decoded per-row task
    pub tasks: Vec<String>,
    /// option = index within the contiguous question_id group (answer order)
    pub options: Vec<i32>,
}

fn corebin_size(n_rows: u64, n_strings: u64, total_tokens: u64, strings_bytes: u64) -> u64 {
    HEADER_SIZE as u64
        + 4 * total_tokens
        + 8 * (n_rows + 1)
        + 4 * 5 * n_rows
        + n_rows
        + 8 * (n_strings + 1)
        + strings_bytes
        + TRAILER_SIZE as u64
}

struct Cursor<'a> {
    data: &'a [u8],
    off: usize,
    end: usize, // end of sections (before trailer)
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], CorebinError> {
        if self.off + n > self.end {
            return Err(CorebinError::SizeMismatch {
                header: self.end as u64 + TRAILER_SIZE as u64,
                actual: self.end,
            });
        }
        let b = &self.data[self.off..self.off + n];
        self.off += n;
        Ok(b)
    }
    fn i32s(&mut self, count: usize) -> Result<Vec<i32>, CorebinError> {
        let b = self.take(4 * count)?;
        Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    fn i64s(&mut self, count: usize) -> Result<Vec<i64>, CorebinError> {
        let b = self.take(8 * count)?;
        Ok(b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

impl Prepared {
    /// Strictly validate and decode corebin v1 bytes.
    pub fn from_bytes(data: &[u8]) -> Result<Prepared, CorebinError> {
        if data.len() < HEADER_SIZE + TRAILER_SIZE {
            return Err(CorebinError::TooSmall(data.len()));
        }
        if &data[0..8] != MAGIC {
            return Err(CorebinError::BadMagic);
        }
        let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
        if version != VERSION {
            return Err(CorebinError::BadVersion(version));
        }
        let n_rows = u32::from_le_bytes(data[12..16].try_into().unwrap()) as u64;
        let n_strings = u32::from_le_bytes(data[16..20].try_into().unwrap()) as u64;
        let reserved = u32::from_le_bytes(data[20..24].try_into().unwrap());
        if reserved != 0 {
            return Err(CorebinError::BadReserved(reserved));
        }
        let total_tokens = u64::from_le_bytes(data[24..32].try_into().unwrap());
        let strings_bytes = u64::from_le_bytes(data[32..40].try_into().unwrap());
        let total_size = u64::from_le_bytes(data[40..48].try_into().unwrap());
        if total_size != data.len() as u64 {
            return Err(CorebinError::SizeMismatch {
                header: total_size,
                actual: data.len(),
            });
        }
        let (payload, trailer) = data.split_at(data.len() - TRAILER_SIZE);
        let trailer_arr: [u8; TRAILER_SIZE] = trailer.try_into().unwrap();
        if sha256::sha256(payload) != trailer_arr {
            return Err(CorebinError::Integrity);
        }
        let expected = corebin_size(n_rows, n_strings, total_tokens, strings_bytes);
        if expected != total_size {
            return Err(CorebinError::InconsistentCounts {
                expected,
                header: total_size,
            });
        }

        let mut cur = Cursor {
            data,
            off: HEADER_SIZE,
            end: data.len() - TRAILER_SIZE,
        };
        let token_ids = cur.i32s(total_tokens as usize)?;
        let row_offsets = cur.i64s((n_rows + 1) as usize)?;
        let qid_idx = cur.i32s(n_rows as usize)?;
        let task_idx = cur.i32s(n_rows as usize)?;
        let score_start = cur.i32s(n_rows as usize)?;
        let score_end = cur.i32s(n_rows as usize)?;
        let gold = cur.i32s(n_rows as usize)?;
        let cropped = cur.take(n_rows as usize)?.to_vec();
        let string_offsets = cur.i64s((n_strings + 1) as usize)?;
        let strings_raw = cur.take(strings_bytes as usize)?.to_vec();
        if cur.off != cur.end {
            return Err(CorebinError::InconsistentCounts {
                expected,
                header: total_size,
            });
        }

        // ---- bounds / validation (mirrors the Python reference reader) ----
        if row_offsets.first() != Some(&0) || row_offsets.last() != Some(&(total_tokens as i64)) {
            return Err(CorebinError::BadRowOffsets);
        }
        for i in 0..n_rows as usize {
            if row_offsets[i + 1] < row_offsets[i] {
                return Err(CorebinError::BadRowOffsets);
            }
        }
        if string_offsets.first() != Some(&0) || string_offsets.last() != Some(&(strings_bytes as i64)) {
            return Err(CorebinError::BadStringOffsets);
        }
        for i in 0..n_strings as usize {
            if string_offsets[i + 1] < string_offsets[i] {
                return Err(CorebinError::BadStringOffsets);
            }
        }
        let mut strings = Vec::with_capacity(n_strings as usize);
        for i in 0..n_strings as usize {
            let a = string_offsets[i] as usize;
            let b = string_offsets[i + 1] as usize;
            let s = std::str::from_utf8(&strings_raw[a..b]).map_err(|_| CorebinError::BadUtf8)?;
            if s.is_empty() {
                return Err(CorebinError::EmptyString);
            }
            strings.push(s.to_string());
        }

        let mut question_ids = Vec::with_capacity(n_rows as usize);
        let mut tasks = Vec::with_capacity(n_rows as usize);
        let mut options = Vec::with_capacity(n_rows as usize);
        let mut last_qid: i64 = -1;
        let mut seen: std::collections::HashSet<i32> = std::collections::HashSet::new();
        for i in 0..n_rows as usize {
            let a = row_offsets[i] as usize;
            let b = row_offsets[i + 1] as usize;
            let n = b - a;
            if n < 1 {
                return Err(CorebinError::EmptyRow(i));
            }
            let s = score_start[i];
            let e = score_end[i];
            if !(s >= 1 && s <= e && (e as usize) <= n) {
                return Err(CorebinError::BadSpan { row: i, start: s, end: e, len: n });
            }
            if gold[i] < -1 {
                return Err(CorebinError::BadGold { row: i, gold: gold[i] });
            }
            if cropped[i] > 1 {
                return Err(CorebinError::BadCropped { row: i, value: cropped[i] });
            }
            let qi = qid_idx[i];
            let ti = task_idx[i];
            if qi < 0 || ti < 0 || qi as u64 >= n_strings || ti as u64 >= n_strings {
                return Err(CorebinError::StringIndexOutOfBounds {
                    row: i,
                    qid: qi,
                    task: ti,
                    n_strings: n_strings as u32,
                });
            }
            for &t in &token_ids[a..b] {
                if t < 0 {
                    return Err(CorebinError::NegativeToken { row: i, token: t });
                }
            }
            if qi as i64 == last_qid {
                options.push(options[i - 1] + 1);
            } else {
                if seen.contains(&qi) {
                    return Err(CorebinError::NonContiguousQuestion { row: i, qid_index: qi });
                }
                seen.insert(qi);
                last_qid = qi as i64;
                options.push(0);
            }
            question_ids.push(strings[qi as usize].clone());
            tasks.push(strings[ti as usize].clone());
        }

        Ok(Prepared {
            n_rows: n_rows as u32,
            n_strings: n_strings as u32,
            total_tokens,
            strings_bytes,
            token_ids,
            row_offsets,
            qid_idx,
            task_idx,
            score_start,
            score_end,
            gold,
            cropped,
            string_offsets,
            strings_raw,
            strings,
            question_ids,
            tasks,
            options,
        })
    }

    /// Read and validate a corebin v1 file.
    pub fn from_file(path: &Path) -> Result<Prepared, CorebinError> {
        let data = std::fs::read(path)?;
        Prepared::from_bytes(&data)
    }

    /// Tokens of row `i`.
    pub fn row_tokens(&self, i: usize) -> &[i32] {
        let a = self.row_offsets[i] as usize;
        let b = self.row_offsets[i + 1] as usize;
        &self.token_ids[a..b]
    }

    /// sha256 over the canonical decoded-record encoding — identical
    /// algorithm to `PreparedDataset.content_digest()` in Python, so equal
    /// digests prove both readers decoded the same bytes to the same
    /// semantics.
    pub fn content_digest(&self) -> String {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(CONTENT_DIGEST_ID);
        buf.extend_from_slice(&self.n_rows.to_le_bytes());
        buf.extend_from_slice(&self.n_strings.to_le_bytes());
        for s in &self.strings {
            let b = s.as_bytes();
            buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
            buf.extend_from_slice(b);
        }
        for i in 0..self.n_rows as usize {
            let q = self.question_ids[i].as_bytes();
            let t = self.tasks[i].as_bytes();
            let a = self.row_offsets[i] as usize;
            let b = self.row_offsets[i + 1] as usize;
            let n = (b - a) as i32;
            buf.extend_from_slice(&(q.len() as u32).to_le_bytes());
            buf.extend_from_slice(q);
            buf.extend_from_slice(&(t.len() as u32).to_le_bytes());
            buf.extend_from_slice(t);
            buf.extend_from_slice(&self.options[i].to_le_bytes());
            buf.extend_from_slice(&self.score_start[i].to_le_bytes());
            buf.extend_from_slice(&self.score_end[i].to_le_bytes());
            buf.extend_from_slice(&self.gold[i].to_le_bytes());
            buf.push(self.cropped[i]);
            buf.extend_from_slice(&n.to_le_bytes());
            // raw little-endian token bytes of the row
            for &tok in &self.token_ids[a..b] {
                buf.extend_from_slice(&tok.to_le_bytes());
            }
        }
        sha256::hex(&buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a tiny corebin v1 in memory (test-only writer, mirrors the
    /// Python reference writer byte layout).
    fn build_fixture() -> Vec<u8> {
        // strings: 0="mcq/0", 1="mcq", 2="lmq/0", 3="lmq"
        let strings: Vec<&str> = vec!["mcq/0", "mcq", "lmq/0", "lmq"];
        let mut strings_raw: Vec<u8> = Vec::new();
        let mut soffs: Vec<i64> = vec![0];
        for s in &strings {
            strings_raw.extend_from_slice(s.as_bytes());
            soffs.push(strings_raw.len() as i64);
        }
        // rows: mcq/0 options 0,1 ; lmq/0 single row
        let row0: Vec<i32> = vec![1, 10, 11, 12]; // bos + 3 tokens, span [1,4)
        let row1: Vec<i32> = vec![1, 10, 13]; // span [1,3)
        let row2: Vec<i32> = vec![1, 20, 21, 22, 23]; // lm, span [2,5)
        let token_ids: Vec<i32> = [row0.clone(), row1.clone(), row2.clone()].concat();
        let row_offsets: Vec<i64> = vec![0, 4, 7, 12];
        let qid_idx: Vec<i32> = vec![0, 0, 2];
        let task_idx: Vec<i32> = vec![1, 1, 3];
        let score_start: Vec<i32> = vec![1, 1, 2];
        let score_end: Vec<i32> = vec![4, 3, 5];
        let gold: Vec<i32> = vec![1, 1, -1];
        let cropped = vec![0u8, 0, 1];
        let n_rows = 3u32;
        let n_strings = strings.len() as u32;
        let total_tokens = token_ids.len() as u64;
        let strings_bytes = strings_raw.len() as u64;
        let total_size = corebin_size(n_rows as u64, n_strings as u64, total_tokens, strings_bytes);

        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&n_rows.to_le_bytes());
        out.extend_from_slice(&n_strings.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&total_tokens.to_le_bytes());
        out.extend_from_slice(&strings_bytes.to_le_bytes());
        out.extend_from_slice(&total_size.to_le_bytes());
        for t in &token_ids {
            out.extend_from_slice(&t.to_le_bytes());
        }
        for v in &row_offsets {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &qid_idx {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &task_idx {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &score_start {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &score_end {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &gold {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&cropped);
        for v in &soffs {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&strings_raw);
        let digest = sha256::sha256(&out);
        out.extend_from_slice(&digest);
        out
    }

    #[test]
    fn roundtrip_fixture() {
        let bytes = build_fixture();
        let p = Prepared::from_bytes(&bytes).expect("fixture must parse");
        assert_eq!(p.n_rows, 3);
        assert_eq!(p.n_strings, 4);
        assert_eq!(p.total_tokens, 12);
        assert_eq!(p.strings, vec!["mcq/0", "mcq", "lmq/0", "lmq"]);
        assert_eq!(p.question_ids, vec!["mcq/0", "mcq/0", "lmq/0"]);
        assert_eq!(p.tasks, vec!["mcq", "mcq", "lmq"]);
        assert_eq!(p.options, vec![0, 1, 0]);
        assert_eq!(p.score_start, vec![1, 1, 2]);
        assert_eq!(p.score_end, vec![4, 3, 5]);
        assert_eq!(p.gold, vec![1, 1, -1]);
        assert_eq!(p.cropped, vec![0, 0, 1]);
        assert_eq!(p.row_tokens(0), &[1, 10, 11, 12]);
        assert_eq!(p.row_tokens(2), &[1, 20, 21, 22, 23]);
        // digest must be stable
        assert_eq!(p.content_digest(), Prepared::from_bytes(&bytes).unwrap().content_digest());
    }

    #[test]
    fn rejects_truncated() {
        let bytes = build_fixture();
        for cut in [0usize, 10, 47, 48, 60, bytes.len() - 1] {
            assert!(Prepared::from_bytes(&bytes[..cut]).is_err(), "cut={}", cut);
        }
    }

    #[test]
    fn rejects_tampered_payload() {
        let mut bytes = build_fixture();
        let n = bytes.len();
        bytes[HEADER_SIZE] ^= 0x01; // flip a token byte -> integrity failure
        assert_eq!(Prepared::from_bytes(&bytes).unwrap_err(), CorebinError::Integrity);
        let _ = n;
    }

    #[test]
    fn rejects_bad_magic_and_version() {
        let mut bytes = build_fixture();
        bytes[0] = b'X';
        assert_eq!(Prepared::from_bytes(&bytes).unwrap_err(), CorebinError::BadMagic);
        let mut bytes = build_fixture();
        bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
        // fix trailer so only version check fires first (version checked before integrity)
        assert_eq!(Prepared::from_bytes(&bytes).unwrap_err(), CorebinError::BadVersion(2));
    }

    #[test]
    fn rejects_bad_span() {
        let mut bytes = build_fixture();
        // score_start of row 0 = 0 -> invalid (predictor would be -1)
        let off = HEADER_SIZE + 4 * 12 + 8 * 4 + 4 * 3 + 4 * 3; // token_ids + row_offsets + qid + task
        bytes[off..off + 4].copy_from_slice(&0i32.to_le_bytes());
        // recompute trailer so the span check (not integrity) fires
        let n = bytes.len();
        let d = sha256::sha256(&bytes[..n - TRAILER_SIZE]);
        bytes[n - TRAILER_SIZE..].copy_from_slice(&d);
        match Prepared::from_bytes(&bytes) {
            Err(CorebinError::BadSpan { row: 0, start: 0, .. }) => {}
            other => panic!("expected BadSpan, got {:?}", other),
        }
    }

    #[test]
    fn rejects_size_mismatch() {
        let mut bytes = build_fixture();
        bytes.extend_from_slice(&[0u8; 4]); // trailing garbage: total_size != len
        assert!(matches!(
            Prepared::from_bytes(&bytes),
            Err(CorebinError::SizeMismatch { .. })
        ));
    }

    #[test]
    fn rejects_non_contiguous_question() {
        // swap qid_idx of rows 1 and 2 -> qid index 0 appears non-contiguously
        let mut bytes = build_fixture();
        let off = HEADER_SIZE + 4 * 12 + 8 * 4; // qid_idx start
        bytes[off + 4..off + 8].copy_from_slice(&2i32.to_le_bytes()); // row1 qid = 2
        bytes[off + 8..off + 12].copy_from_slice(&0i32.to_le_bytes()); // row2 qid = 0
        let n = bytes.len();
        let d = sha256::sha256(&bytes[..n - TRAILER_SIZE]);
        bytes[n - TRAILER_SIZE..].copy_from_slice(&d);
        assert!(matches!(
            Prepared::from_bytes(&bytes),
            Err(CorebinError::NonContiguousQuestion { row: 2, .. })
        ));
    }
}
