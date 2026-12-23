//! `corebin-dump <file.corebin>` — Rust-invoked reader for corebin v1.
//!
//! Prints one JSON object on stdout with the fully decoded flat records and
//! digests (`file_sha256` over the raw bytes, `content_digest` over the
//! canonical decoded records — the same algorithm as Python's
//! `PreparedDataset.content_digest()`).  Exits non-zero with the error on
//! stderr for malformed/incomplete input.  Used by the Python test suite
//! and benchmarks to prove Python and Rust read identical bytes to identical
//! semantics, and to time Rust-invoked reads including conversion.

use std::path::Path;

fn json_escape(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn json_str(s: &str) -> String {
    let mut out = String::new();
    json_escape(s, &mut out);
    out
}

fn json_numbers<T: std::fmt::Display>(values: &[T], out: &mut String) {
    out.push('[');
    for (i, value) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&value.to_string());
    }
    out.push(']');
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: corebin-dump <file.corebin>");
        std::process::exit(2);
    }
    let path = Path::new(&args[1]);
    let raw = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("io error: {}", e);
            std::process::exit(1);
        }
    };
    let p = match corebin::Prepared::from_bytes(&raw) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{}", e);
            std::process::exit(1);
        }
    };
    let file_sha = corebin::sha256::hex(&raw);
    let content_digest = p.content_digest();

    let mut out = String::new();
    out.push_str("{\"ok\":true,\"path\":");
    out.push_str(&json_str(&args[1]));
    out.push_str(&format!(
        ",\"file_sha256\":\"{}\",\"content_digest\":\"{}\"",
        file_sha, content_digest
    ));
    out.push_str(&format!(
        ",\"n_rows\":{},\"n_strings\":{},\"total_tokens\":{},\"strings_bytes\":{}",
        p.n_rows, p.n_strings, p.total_tokens, p.strings_bytes
    ));
    out.push_str(",\"token_ids\":");
    json_numbers(&p.token_ids, &mut out);
    out.push_str(",\"row_offsets\":");
    json_numbers(&p.row_offsets, &mut out);
    out.push_str(",\"qid_idx\":");
    json_numbers(&p.qid_idx, &mut out);
    out.push_str(",\"task_idx\":");
    json_numbers(&p.task_idx, &mut out);
    out.push_str(",\"score_start\":");
    json_numbers(&p.score_start, &mut out);
    out.push_str(",\"score_end\":");
    json_numbers(&p.score_end, &mut out);
    out.push_str(",\"gold\":");
    json_numbers(&p.gold, &mut out);
    out.push_str(",\"cropped\":");
    json_numbers(&p.cropped, &mut out);
    out.push_str(",\"strings\":[");
    for (i, s) in p.strings.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_str(s));
    }
    out.push_str("],\"rows\":[");
    for i in 0..p.n_rows as usize {
        if i > 0 {
            out.push(',');
        }
        let a = p.row_offsets[i] as usize;
        let b = p.row_offsets[i + 1] as usize;
        out.push_str(&format!(
            "{{\"question_id\":{},\"task\":{},\"option\":{},\"score_start\":{},\"score_end\":{},\"gold\":{},\"cropped\":{},\"len\":{}}}",
            json_str(&p.question_ids[i]),
            json_str(&p.tasks[i]),
            p.options[i],
            p.score_start[i],
            p.score_end[i],
            p.gold[i],
            p.cropped[i],
            b - a
        ));
    }
    out.push_str("]}");
    println!("{}", out);
}
