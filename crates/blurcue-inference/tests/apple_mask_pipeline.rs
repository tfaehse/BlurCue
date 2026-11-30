//! Integration test for the Apple SAM host's pure pipeline: planar
//! preprocessing -> fp16 output reading -> layout adaptation -> mux slot
//! extraction -> model-square-to-view mask -> persistence validation.
//!
//! Pure Rust, no objc — runs on any host whenever the `coreml` feature is
//! enabled (`cargo test -p blurcue-inference --features coreml`). It pins
//! the conversion/typing contracts that the real-device verification
//! (G4 Apple) then checks numerically against the exporter.

#![cfg(feature = "coreml")]

use blurcue_inference::PixelView;
use blurcue_inference::sam::SamCandidate;
use blurcue_inference::sam::apple::int_typing;
use blurcue_inference::sam::apple::maskgeom;
use blurcue_inference::sam::apple::{
    DType, FRAME_SIZE, adapt_element_order, element_count, gather_f32, preprocess, slot_plane,
    validate_handoff,
};

/// End-to-end synthetic pass with the shapes the pack declares (contract
/// defaults), on a tiny 4x4 view stretched to the 1008-square model input.
#[test]
fn synthetic_prompt_to_persistable_mask() {
    let view_w = 4u32;
    let view_h = 4u32;
    // 4x4 RGB view: a 2x2 red block in the top-left, gray elsewhere.
    let mut px = vec![64u8; (view_w * view_h * 3) as usize];
    for y in 0..2u32 {
        for x in 0..2u32 {
            let o = (y * view_w * 3 + x * 3) as usize;
            px[o] = 255;
            px[o + 1] = 0;
            px[o + 2] = 0;
        }
    }
    let view = PixelView::new(&px, view_w, view_h, view_w * 3);

    // 1. Preprocess: planar CHW [-1,1] at the model resolution.
    let image_plane = preprocess(&view).expect("preprocess");
    let plane = (FRAME_SIZE * FRAME_SIZE) as usize;
    assert_eq!(image_plane.len(), plane * 3);

    // 2. Pretend the backbone emitted fp16 features: pack them into the
    //    declared output shape and read them back dtype-safely.
    let vis_shape = [5184usize, 1, 256];
    let vis_f32: Vec<f32> = (0..element_count(&vis_shape))
        .map(|i| (i % 7) as f32 - 0.5)
        .collect();
    let mut fp16_bytes = Vec::with_capacity(vis_f32.len() * 2);
    for v in &vis_f32 {
        fp16_bytes.extend_from_slice(
            &blurcue_inference::sam::apple::f16::f32_to_f16_bits(*v).to_le_bytes(),
        );
    }
    let vis = gather_f32(&vis_shape, &[256, 256, 1], &fp16_bytes, DType::Float16)
        .expect("fp16 output read");
    assert_eq!(vis.len(), vis_f32.len());
    assert_eq!(vis, vis_f32, "fp16 round trip must be exact");

    // 3. Layout adaptation to the conditioning graph's declared shape.
    let adapted = adapt_element_order(&vis_shape, &[1, 5184, 256], &vis).expect("layout");
    assert_eq!(adapted, vis);

    // 4. State handoff shape validation (defect 5 regression guard).
    let cond_ptr_shape = [1usize, 16, 256];
    let cond_ptr = blurcue_inference::sam::apple::CapturedTensor::new(
        cond_ptr_shape.to_vec(),
        vec![0.0; element_count(&cond_ptr_shape)],
    )
    .expect("tensor");
    validate_handoff("cond_ptr", &cond_ptr, &[1, 16, 256]).expect("handoff");

    // 5. Mux slot extraction on a [16, 1008, 1008] logits buffer where slot
    //    3 carries the only positive region.
    let slot = 3usize;
    let per = (FRAME_SIZE * FRAME_SIZE) as usize;
    let mut logits = vec![-8.0f32; 16 * per];
    // Positive block around (500, 500)..(507, 507) in model coordinates.
    for y in 500..508 {
        for x in 500..508 {
            logits[slot * per + y * FRAME_SIZE as usize + x] = 3.0;
        }
    }
    let plane_range =
        slot_plane(&[16, FRAME_SIZE as usize, FRAME_SIZE as usize], slot).expect("slot plane");
    let plane = &logits[plane_range];

    // 6. Model square -> view ROI: the 8x8 model block maps to a 8*4/1008
    //    -scaled block in the 4x4 view; rounding outward keeps >= one pixel
    //    (scale 4/1008 shrinks everything below one pixel, so the tight
    //    bounds round to a small nonzero region).
    let roi = maskgeom::model_square_to_view_roi(plane, view_w, view_h, FRAME_SIZE)
        .expect("mask must survive the downscale");
    assert!(roi.bounds.w >= 1 && roi.bounds.h >= 1);
    assert!(roi.bounds.x + roi.bounds.w <= view_w as i32);
    assert!(roi.bounds.y + roi.bounds.h <= view_h as i32);

    // 7. Persistence-boundary validation accepts it.
    let candidate = SamCandidate {
        mask: roi,
        quality: 0.8,
    };
    maskgeom::ensure_persistable_candidate(&candidate, view_w, view_h)
        .expect("candidate must be persistable");

    // 8. Integer typing stays within the mux range.
    assert_eq!(int_typing::slot_index_label(slot).unwrap(), 3);
    assert_eq!(int_typing::box_corner_labels(), [2, 3]);
}

#[test]
fn sentinel_mask_never_becomes_a_candidate() {
    // The fp16 sentinel plane must be detectable, and an empty plane must
    // produce NO roi (the session turns that into a typed error for prompt
    // and into None/absence for step).
    let per = (FRAME_SIZE * FRAME_SIZE) as usize;
    let sentinel = vec![maskgeom::SENTINEL_LOGIT; per];
    assert!(maskgeom::looks_like_sentinel(&sentinel));
    assert!(maskgeom::model_square_to_view_roi(&sentinel, 1920, 1080, FRAME_SIZE).is_none());
    let empty = vec![-0.25f32; per];
    assert!(!maskgeom::looks_like_sentinel(&empty));
    assert!(maskgeom::model_square_to_view_roi(&empty, 1920, 1080, FRAME_SIZE).is_none());
}
