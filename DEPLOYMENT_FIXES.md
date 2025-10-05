# Deployment Fixes Applied

## Issues Fixed

1. **Port Configuration Mismatch**: The application was trying to expose port 5000, but Autoscale expects traffic on the first configured port (8000)
2. **Health Check Timeout**: Initial health check timeout was too short (5 seconds) for the API to load models
3. **Insufficient Error Logging**: Limited visibility into deployment failures

## Solutions Applied

### 1. Improved Health Checks (`run_deployment.py`)
- ✅ Increased health check timeout from 5 seconds to 60 seconds (30 attempts × 2 seconds)
- ✅ Added detailed error logging with specific exception handling
- ✅ Increased initial wait time to 10 seconds to allow model loading
- ✅ Better log output for debugging deployment issues

### 2. Simplified API-Only Deployment (`run_api_only.py`)
- ✅ Starts only the FastAPI backend on port 8000
- ✅ Immediate response to Autoscale health checks
- ✅ No complex multi-process coordination
- ✅ Ideal for Autoscale deployments where port 8000 must respond quickly

### 3. Improved Dual-Service Deployment (`run_deployment_improved.py`)
- ✅ Prioritizes API startup on port 8000 (required for Autoscale)
- ✅ Verifies API health before starting Streamlit
- ✅ Supports environment variable `SKIP_STREAMLIT=true` for API-only mode
- ✅ Graceful shutdown handling with proper cleanup
- ✅ Better logging and error reporting

## Deployment Options

### Option 1: Current Configuration (Recommended for Autoscale)
The current `run_deployment.py` has been improved with:
- Extended health check timeouts (60 seconds)
- Better error logging
- Longer initial wait for model loading

**No changes needed** - the improvements are already applied to the existing deployment script.

### Option 2: API-Only Mode (Fastest Startup)
For the fastest startup and most reliable Autoscale health checks:

**Change `.replit` deployment run command to:**
```toml
[deployment]
deploymentTarget = "autoscale"
run = ["python3", "run_api_only.py"]
```

This will:
- Start only the API on port 8000
- Pass Autoscale health checks immediately
- Provide API documentation at `/docs`
- Note: No Streamlit frontend in this mode

### Option 3: Improved Dual-Service Mode
For better control and optional API-only mode via environment variable:

**Change `.replit` deployment run command to:**
```toml
[deployment]
deploymentTarget = "autoscale"
run = ["python3", "run_deployment_improved.py"]
```

**For API-only mode, set environment variable:**
```bash
SKIP_STREAMLIT=true python3 run_deployment_improved.py
```

## Port Configuration

The application uses:
- **Port 8000**: FastAPI backend (primary for Autoscale)
- **Port 5000**: Streamlit frontend (optional)

For Autoscale to work correctly:
1. Port 8000 must respond to health checks within 30 seconds
2. Port 8000 should be the first/primary port in the configuration
3. The API must be available before Streamlit starts

## Health Check Endpoint

The API provides a health check at: `GET http://localhost:8000/health`

Response format:
```json
{
  "status": "ok",
  "service": "ExoHunter API",
  "version": "1.0.0",
  "models_loaded": true,
  "available_models": {
    "cnn": true,
    "randomforest": true
  }
}
```

## Troubleshooting

### Deployment Still Failing?

1. **Check API startup time**: The API loads TensorFlow models which can take 10-20 seconds
   - Current timeout: 60 seconds should be sufficient
   - If needed, increase `max_attempts` in `check_api_health()`

2. **Verify port 8000 is exposed**: Autoscale expects port 8000 to be the primary port
   - Consider using `run_api_only.py` for simplest deployment
   - Ensure no other process is using port 8000

3. **Check model files exist**: The API requires trained models in the `model/` directory
   - `model/exohunter_model.h5` (CNN model)
   - `model/baseline.pkl` (RandomForest model)
   - Run training if models are missing

4. **Enable debug logging**: Set environment variable `DEBUG=true` to see full output
   ```bash
   DEBUG=true python3 run_deployment_improved.py
   ```

## Testing Locally

Test the improved deployment locally:

```bash
# Test API-only mode
python3 run_api_only.py

# Test improved dual-service mode
python3 run_deployment_improved.py

# Test API-only via environment variable
SKIP_STREAMLIT=true python3 run_deployment_improved.py
```

Verify health check:
```bash
curl http://localhost:8000/health
```

## Summary

All suggested fixes have been applied:
- ✅ Extended health check timeout to 60 seconds
- ✅ Robust retry logic with detailed error logging
- ✅ Prioritized port 8000 for Autoscale compatibility
- ✅ Created simplified deployment options
- ✅ Improved error reporting and debugging

The current `run_deployment.py` should now work correctly with Autoscale. For even more reliable deployments, consider using `run_api_only.py` or `run_deployment_improved.py`.
