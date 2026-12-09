// Hardware-accelerated decode shim.
//
// The Rust FFI in src/ffi.rs only mirrors the leading fields of
// AVCodecContext / AVFrame. Hardware decode needs `hw_device_ctx`,
// `get_format` and `hw_frames_ctx`, which sit deep inside those structs and
// move between FFmpeg releases, so they are touched here, compiled against
// the real headers, instead of through hand-written layouts.

#include <libavcodec/avcodec.h>
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/pixdesc.h>
#include <libavutil/pixfmt.h>

// Hardware pixel format the codec produces on `ctx`'s attached device, or
// AV_PIX_FMT_NONE.
static enum AVPixelFormat hw_format_for(const AVCodecContext *ctx) {
    if (!ctx->hw_device_ctx || !ctx->codec) {
        return AV_PIX_FMT_NONE;
    }
    const AVHWDeviceContext *dev = (const AVHWDeviceContext *)ctx->hw_device_ctx->data;
    for (int i = 0;; i++) {
        const AVCodecHWConfig *cfg = avcodec_get_hw_config(ctx->codec, i);
        if (!cfg) {
            return AV_PIX_FMT_NONE;
        }
        if ((cfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) &&
            cfg->device_type == dev->type) {
            return cfg->pix_fmt;
        }
    }
}

// Pick the hardware format when offered; otherwise the first software
// format. When hardware init fails mid-stream, libavcodec calls this again
// without the hardware format, so decoding continues in software.
static enum AVPixelFormat pick_format(AVCodecContext *ctx, const enum AVPixelFormat *fmts) {
    enum AVPixelFormat hw = hw_format_for(ctx);
    for (const enum AVPixelFormat *p = fmts; *p != AV_PIX_FMT_NONE; p++) {
        if (*p == hw) {
            return *p;
        }
    }
    for (const enum AVPixelFormat *p = fmts; *p != AV_PIX_FMT_NONE; p++) {
        const AVPixFmtDescriptor *d = av_pix_fmt_desc_get(*p);
        if (d && !(d->flags & AV_PIX_FMT_FLAG_HWACCEL)) {
            return *p;
        }
    }
    return AV_PIX_FMT_NONE;
}

// Attach a hardware device of type `type_name` (e.g. "videotoolbox") to an
// unopened decoder. Returns 0 on success, a negative AVERROR when the type
// is unknown, the codec has no decoder for it, or the device cannot open.
int blurcue_hwdec_attach(AVCodecContext *ctx, const AVCodec *codec, const char *type_name) {
    enum AVHWDeviceType type = av_hwdevice_find_type_by_name(type_name);
    if (type == AV_HWDEVICE_TYPE_NONE) {
        return AVERROR(ENOSYS);
    }
    int supported = 0;
    for (int i = 0;; i++) {
        const AVCodecHWConfig *cfg = avcodec_get_hw_config(codec, i);
        if (!cfg) {
            break;
        }
        if ((cfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) &&
            cfg->device_type == type) {
            supported = 1;
            break;
        }
    }
    if (!supported) {
        return AVERROR(ENOSYS);
    }
    AVBufferRef *dev = NULL;
    int rc = av_hwdevice_ctx_create(&dev, type, NULL, NULL, 0);
    if (rc < 0) {
        return rc;
    }
    ctx->hw_device_ctx = dev; // ownership moves to the codec context
    ctx->get_format = pick_format;
    return 0;
}

// If `frame` lives in GPU memory, download it into system memory in place
// (`scratch` is an allocated, empty frame used for the transfer). Returns 1
// when a download happened, 0 for a frame already in system memory, or a
// negative AVERROR.
int blurcue_hwdec_download(AVFrame *frame, AVFrame *scratch) {
    if (!frame->hw_frames_ctx) {
        return 0;
    }
    int rc = av_hwframe_transfer_data(scratch, frame, 0);
    if (rc < 0) {
        av_frame_unref(scratch);
        return rc;
    }
    rc = av_frame_copy_props(scratch, frame);
    if (rc < 0) {
        av_frame_unref(scratch);
        return rc;
    }
    av_frame_unref(frame);
    av_frame_move_ref(frame, scratch);
    return 1;
}
