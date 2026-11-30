Q:I have developed video upscaling pipeline using directML some FSRCNN and ESPCN x2 models and RealESRGAN 2x and 4x models, so I wonder, how, instead of just upscaling the video which keeps the noise/compression artifacts and etc, I drive my pipeline the way to reduce the negative effects of compression, also low res videos still produce upscale but visibly blurry result


A:# Improving Your Upscaling Pipeline for Compression Artifacts & Blur

Great project! The core issue is that pure upscalers (especially FSRCNN/ESPCN) are trained on *clean* downscaled images, so they faithfully reproduce (and even amplify) noise and compression artifacts. Here's how to fix that.

## The Root Problem

Your models were likely trained with **bicubic-only degradation**:
```
HR → bicubic downscale → LR → model learns to invert
```
Real low-res video has: **compression (JPEG/H.264 blocking), noise, blur, ringing, chroma subsampling**. Classic ESPCN/FSRCNN have no idea how to handle these.

## Solution Strategies (in order of effort/impact)

### 1. Pre-process Before Upscaling (Easiest, Big Win)
Add a restoration/denoise stage *before* your upscaler:

```python
# Pipeline order
frame → denoise/deblock → restore → upscale → (optional) sharpen
```

- **FFmpeg filters** (fast, free, GPU-friendly):
  ```bash
  # Deblocking + denoising
  -vf "hqdn3d=4:3:6:4.5,deblock,unsharp=5:5:0.3"
  # Or NLMeans for better quality (slower)
  -vf "nlmeans=s=3.0"
  ```
- **Temporal denoising** is key for video — it uses neighboring frames to distinguish real detail from noise/compression that flickers frame-to-frame.

### 2. Use Models Trained with Realistic Degradation
This is why **Real-ESRGAN outperforms FSRCNN/ESPCN** on real content — it was trained on a *high-order degradation model*:

- blur → downscale → noise → JPEG compression → (repeat) → sinc filter

**Recommendation:** Route noisy/compressed content to **Real-ESRGAN** and reserve FSRCNN/ESPCN only for already-clean sources.

Consider these specialized models:
- **Real-ESRGAN (anime/general variants)** — you have these
- **RealESRGAN-x4plus with denoise strength control**
- **SwinIR-Real** / **BSRGAN** — explicitly built for blind restoration
- **AnimeVideo / RealESRGANv3** — optimized for video specifically

### 3. Add Degradation-Aware Routing (Smart Pipeline)
Analyze each clip/frame and choose the path:

```python
def choose_pipeline(frame):
    noise = estimate_noise(frame)          # e.g., Laplacian variance
    blockiness = detect_jpeg_blocking(frame)
    sharpness = measure_sharpness(frame)
    
    if blockiness > threshold or noise > threshold:
        return "denoise -> RealESRGAN"      # restoration-focused
    elif sharpness < threshold:
        return "deblur -> RealESRGAN"       # blurry source
    else:
        return "ESPCN/FSRCNN"               # clean, fast path
```

Metrics you can compute cheaply:
- **Blockiness:** measure gradient discontinuities at 8×8 boundaries
- **Noise:** high-frequency energy / Laplacian variance
- **Blur:** variance of Laplacian (low = blurry)

### 4. Addressing the "Blurry Result" Problem
Blurry low-res upscales happen because the source genuinely lacks detail. Options:

- **GAN-based models hallucinate plausible detail** (Real-ESRGAN) vs. PSNR-oriented models (FSRCNN) that produce safe, blurry averages. Prefer GAN models for perceptual sharpness.
- **Mild post-sharpening** (CAS – Contrast Adaptive Sharpening, available in FidelityFX; it's directML-friendly) after upscale.
- **Avoid over-sharpening** which re-introduces artifact appearance.

### 5. Temporal Consistency (Critical for Video)
Frame-by-frame upscaling causes flicker. Consider:
- Models like **Real-ESRGAN AnimeVideo** or dedicated VSR models (**BasicVSR++**, **EDVR**) that use multiple frames
- At minimum, apply temporal denoising first so artifacts don't flicker randomly

## Recommended Revised Pipeline

```
1. Decode frame(s)
2. Temporal denoise (FFmpeg hqdn3d/nlmeans or a denoise model)
3. Deblock (if compression detected)
4. Degradation analysis → route
5. Upscale:
      - clean  → ESPCN/FSRCNN (fast)
      - noisy/compressed → Real-ESRGAN (robust)
6. Light CAS sharpening (optional)
7. Encode with good settings (CRF 16–18, slow preset)
```

## A Few Questions to Tailor Advice
1. What's your typical **source resolution and content type** (anime, real footage, screen recordings)?
2. Are you running **real-time** or offline batch?
3. Is DirectML a hard requirement, or could you use ONNX Runtime / TensorRT for more model options?

Want me to go deeper on any stage — e.g., the degradation-detection code, FFmpeg denoise tuning, or integrating a restoration model like SwinIR into DirectML?




Q: content type may differ, I test every type of the video, I allow user to select model to work on video with offline and same online, I want to receive true upscaled and fixed video - mainly focus on removing compression artifacts and etc. Basically my main concern so far is videos keeping their artifacts or new ones are introduced as the result of inference (on any model btw, its just the strength of artifacts that differs) - what is the point having such video, it will still look bad on 4k native display upscaled, same as full hd on full hd display



A: Fixing Artifact Preservation/Amplification in Your Pipeline
You've nailed the core issue: an upscaler is not a restorer. It faithfully reproduces whatever it sees, and because it increases resolution, it makes existing artifacts more visible and sharper, not less. You need a dedicated restoration stage that runs before (or instead of relying on) upscaling.
Why Artifacts Survive AND Get Amplified
Model type Behavior with artifacts
FSRCNN / ESPCN PSNR-oriented, treats blocking/noise as "signal" → upscales it sharply
Real-ESRGAN Trained on degradations, but if input degradation exceeds its training range, it misinterprets artifacts as texture and hallucinates new garbage
That second row is your "new artifacts introduced by inference" problem. The model sees JPEG blocking and thinks "this is a detailed edge" → sharpens it into a worse artifact.
The Key Insight: Separate Restoration from Upscaling
BAD:   degraded → upscale → (sharp artifacts + hallucinations)
GOOD:  degraded → RESTORE/clean → upscale → clean result
The restoration stage must remove degradation at the native resolution first, giving the upscaler a clean input it was actually trained to handle.
Recommended Multi-Stage Pipeline
Stage 1 — Degradation Analysis (per clip, or per scene)
Measure what you're dealing with so you don't over/under-process:
metrics = {
    "blockiness":  measure_8x8_boundary_discontinuity(frame),
    "noise":       estimate_noise_sigma(frame),       # MAD on wavelet HH
    "blur":        laplacian_variance(frame),
    "banding":     detect_gradient_banding(frame),
}
Stage 2 — Restoration (THE missing piece)
This is what your pipeline currently lacks. Options by quality/speed:
Dedicated restoration models (best results):
- SCUNet — excellent blind denoising + JPEG artifact removal, pairs perfectly before upscaling
- FBCNN — flexible JPEG artifact removal with a controllable quality-factor input (huge for you since artifact strength varies)
- SwinIR (color JPEG / denoise variants) — strong but slower
- NAFNet — fast, strong deblur/denoise
- DPIR — tunable denoiser
Classic (fast, DirectML-free, good fallback):
# Temporal is critical for video — artifacts flicker, real detail doesn't
ffmpeg -vf "hqdn3d=4:3:6:4.5, deband, deblock=alpha=0.1" ...
# or stronger spatial-temporal:
-vf "nlmeans=s=3.0:p=7:r=15, pp7"
Why temporal matters so much here: Compression artifacts and noise change position/pattern every frame, while true detail stays consistent. Temporal filtering exploits this to distinguish them — something single-frame restoration can't do.
Stage 3 — Upscale (your existing models)
Now feed the cleaned frame to ESPCN/FSRCNN/Real-ESRGAN.
Stage 4 — Light finishing
Optional CAS sharpening, grain reinjection (prevents the "plastic" look).
Critical: Control Model Strength
Since you let users pick models, give the restoration stage a strength slider, because this is the #1 cause of either leftover artifacts (too weak) or hallucinated/plastic results (too strong):
# FBCNN is ideal — it literally takes a quality-factor parameter
restored = fbcnn(frame, quality_factor=estimated_qf)  # auto from analysis

# Or blend restored with original to control strength
output = alpha * restored + (1 - alpha) * original  # alpha = 0.5–0.9
Specifically Preventing Hallucinated Artifacts from Upscalers
1. Clean before upscaling (restoration stage above) — removes the artifact the model would misread.
2. Tile overlap / padding — Real-ESRGAN tiling produces seam artifacts; use overlapping tiles with blending.
3. Don't double-GAN — running a GAN upscaler on already-GAN-cleaned content stacks hallucinations. Pick restoration (non-GAN like SCUNet) → upscale (GAN like Real-ESRGAN).
4. Match model to content — route anime vs. live-action to appropriate model variants; a photo model on anime invents texture.
5. Blend output with a conservative upscale for safety:
  
 final = blend(realesrgan_out, lanczos_upscale, weight=0.8)
Suggested Pipeline for Your App
                 ┌─ analyze degradation ─┐
Decode frame(s) ─┤                        ├─> choose restore strength
                 └────────────────────────┘
      │
      ▼
Temporal denoise (always, light) 
      │
      ▼
Restoration model (SCUNet / FBCNN) ── strength from analysis/user slider
      │
      ▼
Upscale (user-selected: ESPCN / FSRCNN / RealESRGAN 2x/4x)
      │
      ▼
CAS sharpen + optional grain  →  Encode (CRF 16–18, slow)
Practical Priorities For You
1. Add FBCNN or SCUNet as a restoration pre-pass — this alone will transform your results. FBCNN is my top pick because its quality-factor input directly matches your "artifact strength differs per video" observation.
2. Add temporal denoising — biggest video-specific win, kills flicker and moving artifacts.
3. Expose restoration strength to users alongside model choice.
4. Route GAN vs non-GAN carefully to avoid hallucination stacking.
————
A couple of things that'll let me get more specific:
1. Are you able to add new ONNX models (SCUNet/FBCNN export to ONNX and run on DirectML), or are you locked to your current model set?
2. Is your current processing strictly frame-by-frame, or can you buffer multiple frames (needed for temporal filtering)?
3. What's your encode step — because a weak final encode can re-introduce compression artifacts you just removed.
Answer those and I'll give you concrete model choices + ONNX/DirectML integration specifics.








NOTES: All four pieces are implemented and the pipeline is adjusted for the RX 6700 XT. I tested everything on this Intel laptop; nothing was run on the AMD card, and the AMF encoder in particular is unmeasured. The changes and reasoning are in a new Ukrainian entry at the top of [VIDEO_UPSCALING_DEVELOPMENT_LOG.md](VIDEO_UPSCALING_DEVELOPMENT_LOG.md). Nothing is committed.

**The four items you asked for:**
- **Image denoiser:** the old "pick the filter closest to the noisy input" logic is gone. It now measures the noise level and applies a bilateral filter matched to it, tuned on real photos. That beats the old picker at every noise level (for example 28.4 → 34.2 dB at moderate noise), and it runs on OpenCL (65 ms vs 397 ms for 12 MP).
- **CPU-fallback sharpening:** the sharpener now leaves noise and faint block edges alone. The gain is small: about 5% less visible block grid at the same fidelity.
- **Temporal denoise (video):** new Off / Light / Strong option. It averages motion-aligned neighbouring frames: +5.4 / +7.0 dB on noisy video, +0.8 / +1.9 dB on compression flicker, with no ghosting at scene cuts or on fast motion.
- **FBCNN for images:** the image upscale panel now has the same artifact-removal option as video.

**Changes for the RX 6700 XT:**
- **Bigger tiles:** video, FBCNN and image upscaling now run the whole frame as one tile if it fits the DirectML memory limit you measured on that card, otherwise as the fewest equal tiles that fit. 1080p → 4K went from 28.0 to 19.0 s/frame here, and 4K sources drop from 60 DirectML calls per frame to 4.
- **OpenCL device:** your i5-11400 has its own iGPU, which OpenCV might pick by default. The app now selects the Radeon explicitly at startup and logs the choice (`opencl_device`).
- **Temporal filter placement:** it runs on the GPU when that GPU is discrete. On the Intel iGPU it actually ran slower next to Real-ESRGAN, so there it stays on the CPU while a model is running.
- **Hardware encoding:** export tries Quick Sync, then AMF, then x264. Quick Sync was 3.6× faster than x264 here at equal or better PSNR.

**Also fixed:** a step that converted every video frame through PIL and back for no effect, costing 232 ms per 1080p frame; and a wrong default model name that made the CPU fallback fail on its first run.

**FP16 vs FP32:** both of your test runs used the FP32 model. FP16 is 1.66× faster with visually identical output (49.6 dB apart), and RDNA2 runs FP16 at double rate, so use FP16.

**Left as is:** hardware video decoding (it returns zero frames on this driver, and CPU decode at 218 fps isn't a bottleneck) and the lock that stops two DirectML models running at once (your earlier measurements show parallel runs gain at most 10%).

**To check on the RX 6700 XT:**
1. In `app_logs/logs.txt`, `opencl_device` should show the Radeon with `discrete: true`, and `video_encoder_selected` names the encoder chosen.
2. Run `python scripts/benchmark_encoders.py --input <clip> --size 3840x2160`. If AMF trails x264 by more than about 0.5 dB, remove it from `HARDWARE_ENCODERS` in [media_exporter.py](core/services/media_exporter.py).
3. Run a 4K source with FBCNN and check it doesn't hit `887A0001`.



The encode fix and the FBCNN artifact-removal pre-pass are both in. The backend is tested end-to-end, but I haven't clicked through the new UI controls in the app. Nothing is committed.

**1. Encode:** Upscaled frames now go straight into one FFmpeg process as raw frames, with the audio added in the same pass (libx264 `slow`, CRF 16). The `mp4v` intermediate and second re-encode are gone, and clip cutting uses the same settings ([media_exporter.py](core/services/media_exporter.py)). I measured both versions on identical upscaled frames:

| Encode | PSNR vs. raw upscaled frames | Size |
|---|---|---|
| Old (`mp4v` → x264 veryfast CRF 18) | 30.37 dB | 211 KB |
| New (raw → x264 slow CRF 16) | 30.76 dB | 350 KB |

The gain is small on this synthetic clip and files are about 65% larger. The remaining loss is most likely the 4:2:0 colour subsampling, which both versions share.

**2. FBCNN artifact removal:** It runs at the source resolution in the reader thread, before upscaling. The video panel has a new "Artifact removal (FBCNN)" option with Off / Auto / Manual strength (0–100).
- **Model:** [fbcnn_arch.py](core/models/fbcnn_arch.py) is a trimmed copy of the official network. It loads the released weights exactly and matches the reference to about 1e-6.
- **Results:** On DirectML the output matches PyTorch to 53 dB. On a heavily compressed JPEG (quality 20) test image it raised PSNR from 22.1 to 26.7 dB. Auto chose about the same strength as manual 80.
- **Plumbing:** [onnx_io.py](core/models/onnx_io.py) now keeps the strength input instead of dropping it, and [restorer.py](core/models/restorer.py) handles finding, exporting and building the model.
- **Weights:** I downloaded `fbcnn_color.pth` into `weights/restore/` and exported FP32 and FP16 ONNX. Setup is documented in [MODEL_WEIGHTS.md](MODEL_WEIGHTS.md).

**Crash found and fixed:** With restoration on, the process segfaulted. Running two DirectML models at the same time from different threads isn't safe: I reproduced intermittent `80004005` errors with a minimal script. All DirectML inference now goes through one lock in [onnx_realesrganer.py](core/models/onnx_realesrganer.py), and two full test runs passed after that.

**Things to know:**
- **Speed:** FBCNN costs about as much GPU time as Real-ESRGAN, roughly 1 s per 640×360 frame on this machine. Because of the lock it can't overlap with upscaling, so turning it on roughly doubles processing time. The time estimate doesn't include it yet.
- **Flicker:** Auto mode estimates strength per frame, and above about 1080p per tile, so it could flicker or show tile edges. Manual strength is stable.
- **FFmpeg:** It isn't installed on this machine, and the app needs it for video upscaling. I tested with a temporary copy, which I've deleted.
- **Linting:** `ruff`, `ty` and `node` aren't installed, so I could only compile-check the Python.

**Not changed:** the image denoiser that picks the weakest filter, the sharpening in the CPU fallback, temporal denoising, and restoration for single images. `issues.md` and your edit to `video/__init__.py` were already there before I started, and I didn't touch them.