@echo off
setlocal
cd /d "%~dp0"

echo === Matheus GPT Codex: instalacao no seu PC ===
where python >nul 2>nul
if errorlevel 1 (
  echo Instale o Python 3.11 ou 3.12 em https://www.python.org/downloads/ e marque "Add python.exe to PATH".
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Criando ambiente Python...
  python -m venv .venv
)
.venv\Scripts\python.exe -m pip install --upgrade pip
echo Instalando torch (CPU), numpy e transformers...
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
.venv\Scripts\python.exe -m pip install numpy==2.5.5 transformers==5.27.1 huggingface_hub

echo Baixando o llama-server do Windows...
if not exist "llama\llama-b13665\llama-server.exe" (
  powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://github.com/ggml-org/llama.cpp/releases/download/b13665/llama-b13665-bin-win-cpu-x64.zip' -OutFile 'llama.zip'; Expand-Archive -Path 'llama.zip' -DestinationPath 'llama' -Force; Remove-Item 'llama.zip' -Force"
)
echo Baixando o modelo base GGUF (~491 MB)...
if not exist "model\gguf\qwen2.5-0.5b-instruct-q4_k_m.gguf" (
  powershell -NoProfile -Command "New-Item -ItemType Directory -Force -Path 'model\gguf' | Out-Null; Invoke-WebRequest -Uri 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf' -OutFile 'model\gguf\qwen2.5-0.5b-instruct-q4_k_m.gguf'"
)

echo Baixando os livros classicos para a biblioteca (12 livros)...
.venv\Scripts\python.exe -c "import biblioteca; biblioteca.baixar_livros()"

echo.
echo === Pronto ===
echo Para usar o site:      iniciar_no_pc.bat
echo Para usar o terminal:  matheus            (ou: matheus "sua pergunta")
echo.
choice /C SN /M "Iniciar o motor do Matheus GPT agora"
if errorlevel 2 goto :fim
start "" http://localhost:3000
.venv\Scripts\python.exe server.py
:fim
pause
