@echo off
title Smart Glasses v2 - GPU & Server Setup
echo ============================================================
echo   Installing CUDA PyTorch + Server Dependencies (tfjs_env)
echo ============================================================
echo.
call "%~dp0..\tfjs_env\Scripts\activate.bat"
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r "%~dp0..\requirements-server.txt"
echo.
echo Done! Verify GPU status:
python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
pause
