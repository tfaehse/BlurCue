// Shared minimal npz/npy reader for the golden fixtures (zip archive of
// npy entries). Included by `tracking_golden.rs` and `segmentation_golden.rs`.

use std::path::Path;

pub fn read_npz(path: &Path) -> Vec<(String, NpyArray)> {
    let file = std::fs::File::open(path).expect("open npz");
    let mut archive = zip::ZipArchive::new(file).expect("zip archive");
    let mut out = Vec::new();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).expect("zip entry");
        let name = entry.name().trim_end_matches(".npy").to_string();
        let mut raw = Vec::new();
        std::io::Read::read_to_end(&mut entry, &mut raw).expect("read entry");
        out.push((name, parse_npy(&raw)));
    }
    out
}

pub enum NpyArray {
    F32(Vec<f32>),
    F64(Vec<f64>),
    U8(Vec<u8>),
    I64(Vec<i64>),
}

impl NpyArray {
    pub fn f32(&self) -> Vec<f32> {
        match self {
            NpyArray::F32(v) => v.clone(),
            NpyArray::F64(v) => v.iter().map(|&x| x as f32).collect(),
            NpyArray::U8(v) => v.iter().map(|&x| x as f32).collect(),
            NpyArray::I64(v) => v.iter().map(|&x| x as f32).collect(),
        }
    }

    pub fn u8(&self) -> Vec<u8> {
        match self {
            NpyArray::U8(v) => v.clone(),
            other => other.f32().iter().map(|&x| x as u8).collect(),
        }
    }

    pub fn f64(&self) -> Vec<f64> {
        match self {
            NpyArray::F64(v) => v.clone(),
            other => other.f32().iter().map(|&x| x as f64).collect(),
        }
    }
}

fn parse_npy(raw: &[u8]) -> NpyArray {
    assert!(raw.starts_with(b"\x93NUMPY"), "not an npy buffer");
    let major = raw[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([raw[8], raw[9]]) as usize
    } else {
        u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize
    };
    let dict_start = if major == 1 { 10 } else { 12 };
    let header = String::from_utf8_lossy(&raw[dict_start..dict_start + header_len]).to_string();

    let descr = extract_str(&header, "'descr'").replace('\'', "");
    let shape_raw = header
        .split("'shape'")
        .nth(1)
        .expect("shape key")
        .split('(')
        .nth(1)
        .expect("shape tuple")
        .split(')')
        .next()
        .expect("shape tuple close")
        .to_string();
    // (Shapes were asserted at fixture generation time; the Rust side reads
    // the flat data buffers.)
    let _ = shape_raw;
    let data = &raw[dict_start + header_len..];

    match descr.as_str() {
        "|u1" => NpyArray::U8(data.to_vec()),
        "<f4" => {
            let v = data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            NpyArray::F32(v)
        }
        "<f8" => {
            let v = data
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            NpyArray::F64(v)
        }
        "<i8" => {
            let v = data
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            NpyArray::I64(v)
        }
        other => panic!("unsupported npy dtype {other}"),
    }
}

fn extract_str(header: &str, key: &str) -> String {
    let idx = header.find(key).expect("key present");
    let rest = &header[idx + key.len()..];
    let start = rest.find('\'').expect("quote");
    let end = rest[start + 1..].find('\'').expect("closing quote");
    rest[start + 1..start + 1 + end].to_string()
}
