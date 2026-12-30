//! The Rust BPE: pre-tokenization, training, encode/decode round-trip, file formats.

use std::collections::HashMap;

use ffhq_diffusion_rs::bpe::{for_each_pretoken, Bpe};

#[test]
fn pretoken_matches_the_gpt2_pattern() {
    let text = b"Hello world, it's 42!";
    let mut out: Vec<String> = Vec::new();
    for_each_pretoken(text, |w| out.push(String::from_utf8_lossy(w).to_string()));
    println!("{:?}", out);
    assert_eq!(out, vec!["Hello", " world", ",", " it", "'s", " 42", "!"]);
}

#[test]
fn train_encode_decode_roundtrip() {
    let text = "once upon a time there was a little girl . she lived in a small village . \
                one day she found a bird with a broken wing . she took it home .";
    let (vocab, merges) = Bpe::train_bpe(text.as_bytes(), 300);
    println!("vocab {} merges {}", vocab.len(), merges.len());
    assert_eq!(vocab.len(), 300);
    assert_eq!(merges.len(), 44);
    let bpe = Bpe::from_parts(vocab, &merges);

    let ids = bpe.encode(text);
    assert!(!ids.is_empty());
    assert!(ids.iter().all(|&i| (i as usize) < 300));
    assert_eq!(bpe.decode(&ids), text.as_bytes(), "decode(encode(text)) == text");
    assert!(ids.len() < text.len() / 2, "merges should shrink the text: {} ids", ids.len());

    // the cached path (bpetool encode) gives the same ids
    let mut cache: HashMap<Vec<u8>, u32> = HashMap::new();
    let mut table: Vec<Vec<u32>> = Vec::new();
    let mut out = Vec::new();
    bpe.encode_bytes(text.as_bytes(), &mut cache, &mut table, &mut out);
    assert_eq!(out, ids, "encode_bytes with a cache");

    // save / load round-trip (same files as tools/bpe.py)
    let dir = std::env::temp_dir().join("ffhq_bpe_test");
    let d = dir.to_str().unwrap().to_string();
    bpe.save(&d).unwrap();
    let back = Bpe::load(&d).unwrap();
    assert_eq!(back.len(), 300);
    assert_eq!(back.encode(text), ids);
    assert_eq!(back.decode(&ids), text.as_bytes());
}
