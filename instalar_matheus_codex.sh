#!/usr/bin/env bash
# Instalador do Matheus GPT Codex para Linux.
# Uso: bash instalar_matheus_codex.sh
set -e
cd "$(dirname "$0")"
ORIGEM="$PWD"
echo "=== Matheus GPT Codex: instalacao no Linux ==="

if ! command -v python3 >/dev/null 2>&1; then
  echo "Instale o python3 (ex.: sudo apt install python3 python3-venv) e rode de novo."
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "Criando ambiente Python..."
  python3 -m venv .venv
fi
if [ ! -f ".venv/.matheus_deps" ]; then
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  echo "Instalando torch (CPU), numpy e transformers (pode demorar)..."
  .venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
  .venv/bin/pip install numpy==2.5.5 transformers==5.27.1 huggingface_hub
  touch .venv/.matheus_deps
fi

echo "Baixando o llama-server e o modelo base GGUF (~491 MB)..."
.venv/bin/python -c "from llm import download_llama, download_gguf; download_llama(); download_gguf()"

echo "Baixando os livros classicos para a biblioteca (12 livros)..."
.venv/bin/python -c "import biblioteca; biblioteca.baixar_livros()"

criar_comando() {
  local destino="$1"
  mkdir -p "$(dirname "$destino")"
  cat > "$destino" <<EOF
#!/usr/bin/env bash
export MATHEUS_HOME="$ORIGEM"
exec "$ORIGEM/.venv/bin/python" "$ORIGEM/cli/matheus_tui.py" "\$@"
EOF
  chmod +x "$destino"
}

# Comando na pasta do projeto (funciona como ./matheus mesmo sem PATH).
criar_comando "$ORIGEM/matheus"
# Comando global.
criar_comando "$HOME/.local/bin/matheus"

adicionar_path() {
  local arq="$1"
  [ -f "$arq" ] || return 0
  # So pula se ja existir uma linha ativa que coloque ~/.local/bin no PATH.
  if grep -qsE '^[[:space:]]*(export[[:space:]]+)?PATH=.*\.local/bin' "$arq"; then
    return 0
  fi
  printf '\n# Matheus GPT Codex\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$arq"
  echo "PATH atualizado em: $arq"
}
adicionar_path "$HOME/.bashrc"
adicionar_path "$HOME/.zshrc"
adicionar_path "$HOME/.profile"

echo ""
echo "=== Pronto ==="
echo ""
echo "Comando instalado em: $HOME/.local/bin/matheus"
echo "Atalho tambem em:     $ORIGEM/matheus"
echo ""
echo "AGORA, para valer nesta janela do terminal, rode:"
echo "    source ~/.bashrc"
echo "Depois digite:  matheus"
echo ""
echo "Se ainda nao achar, use o caminho completo:  $ORIGEM/matheus"
echo "Ou feche e abra o terminal."
echo "Se o motor nao estiver ligado, o matheus liga sozinho."
