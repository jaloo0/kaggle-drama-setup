# CUDA Driver Issue - AutoDrama Studio Fix Plan

## Problem Summary

When running AutoDrama Studio on Kaggle GPU T4 x2, the model load hangs with the error:
> "Could not find cuda drivers on your machine, GPU will not be used."

The logs show:
- ✅ Weights download successfully from Kaggle dataset
- ✅ GPU T4 x2 detected: "GPU 0: Tesla T4 (14.6 GB, sm_75)" and "GPU 1: Tesla T4 (14.6 GB, sm_75)"
- ✅ "Wan2GP fixes: 7/7 applied"
- ❌ "Could not find cuda drivers on your machine, GPU will not be used."
- ❌ Model load gets stuck: "Loading LTX-2.5 22B Distilled (INT8 ConvRot) + Gemma-4 12B (INT8 ConvRot)..."

**Root Cause**: The Kaggle container has GPUs but the Python process cannot access CUDA drivers. The INT8 ConvRot backend requires CUDA to initialize.

This is primarily a Kaggle environment issue, but AutoDrama Studio can add safeguards.

## Files to Modify

### 1. `notebook_template.py` - CELL1 (setup cell)

**Add CUDA availability check at the start of CELL1:**

```python
# Add after line 72 (the progress write)
write_result("running", progress="setup: installing dependencies and downloading model weights")

# NEW: Check CUDA availability early
try:
    import torch
    if not torch.cuda.is_available():
        write_result("error", error="CUDA not available - cannot run LTX-2.5 on GPU. This notebook requires Kaggle GPU T4 with CUDA drivers.")
        # Exit the notebook early
        import sys
        sys.exit(0)
except ImportError:
    pass  # torch may not be installed yet
```

**Also add CUDA driver version info to the setup progress:**

```python
# After weights are confirmed downloaded
write_result("running", progress="setup: verifying CUDA environment")
try:
    import torch
    cuda_version = torch.version.cuda
    gpu_count = torch.cuda.device_count()
    for i in range(gpu_count):
        gpu_name = torch.cuda.get_device_name(i)
        write_result("progress", progress=f"CUDA {cuda_version} • GPU {i}: {gpu_name}")
except Exception:
    write_result("progress", progress="CUDA check: could not determine driver version")
```

### 2. `notebook_template.py` - CELL2 (Step 2 engine)

**Add CUDA verification before model load in the batch driver:**

Add near the top of BATCH_DRIVER, before `generate_in_thread` calls:

```python
# Verify CUDA is available before any scene generation
try:
    import torch
    if not torch.cuda.is_available():
        write_result("error", error="CUDA not available during batch render. The GPU drivers may not be accessible in this Kaggle container.")
        # Force exit to stop GPU billing
        import sys
        sys.exit(0)
except ImportError:
    pass
```

### 3. `app.py` - Pre-flight verification

**Add CUDA test to the "4. Run CPU Smoke Test" section:**

The existing smoke test already pushes with `enable_gpu=False`. We should add a CUDA-available check that warns users if they're trying to push to GPU without proper drivers.

In the "0 · Pre-flight verification" expander, add a CUDA check:

```python
# Add after the Kaggle auth test
if c_k.button("3. Test Kaggle Auth", disabled=not (has_ku and has_kk)):
    ok_k, out_k = run_kaggle(["kernels", "list", "--mine", "--page-size", "1"], timeout=30)
    ss["pf_kaggle"] = (ok_k, "Kaggle auth OK" if ok_k else out_k.strip())
    if "pf_kaggle" in ss:
        (c_k.success if ss["pf_kaggle"][0] else c_k.error)(ss["pf_kaggle"][1])

# NEW: Add CUDA availability test
if c_k.button("3. Test CUDA Availability", disabled=not (has_ku and has_kk)):
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        gpu_count = torch.cuda.device_count() if cuda_ok else 0
        if cuda_ok:
            for i in range(gpu_count):
                gpu_name = torch.cuda.get_device_name(i)
                ss["pf_cuda"] = (True, f"CUDA available • GPU {i}: {gpu_name}")
        else:
            ss["pf_cuda"] = (False, "CUDA not available - GPU drivers not accessible")
    except ImportError:
        ss["pf_cuda"] = (False, "PyTorch not installed")
    if "pf_cuda" in ss:
        (c_k.success if ss["pf_cuda"][0] else c_k.error)(ss["pf_cuda"][1])
```

### 4. `app.py` - Disabled GPU button when CUDA unavailable

**Modify the "🚀 Push to Kaggle and render" button to check CUDA:**

Add a check before pushing to GPU:

```python
# Before the push_kernel call, add:
try:
    import torch
    cuda_available = torch.cuda.is_available()
    if not cuda_available:
        st.error("⚠ CUDA not available - GPU drivers not accessible in this environment. "
                 "The model load will hang. Consider using enable_gpu=False for a CPU smoke test first.")
        st.stop()
except ImportError:
    pass  # torch not installed yet
```

## User Instructions

### For Kaggle Users:

1. **This is a Kaggle container limitation** - The T4 GPUs are present but CUDA drivers may not be fully accessible to all Python processes.

2. **Use the CPU smoke test first**: 
   - Click "4. Run CPU Smoke Test" in the sidebar
   - This pushes a CPU-only notebook to verify push/polling/output download works
   - It uses `enable_gpu=False` so no GPU is billed

3. **If you must use GPU**:
   - Ensure you're running in a Kaggle kernel with `enable_gpu=True`
   - The container needs proper CUDA toolkit installed
   - Some Kaggle GPU kernels have restricted CUDA access for security

4. **Workaround**: If CUDA isn't available, you can still use the system for:
   - Shot list generation (Gemini, no GPU needed)
   - CPU rendering (slower, but works)
   - Post-processing and stitching

## Expected Outcome

After these fixes:
- Users get immediate feedback if CUDA isn't available (fail fast, don't hang)
- The smoke test provides a safe way to verify the workflow works
- Clear error messages guide users on next steps
- GPU billing stops immediately if CUDA unavailable