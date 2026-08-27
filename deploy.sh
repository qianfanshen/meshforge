#!/usr/bin/env bash
# MeshForge → GitHub Pages 一键部署
# 前提(只需一次): 在 github.com/new 创建空仓库 qianfanshen/meshforge(什么都不要勾选)
set -euo pipefail

git remote get-url origin >/dev/null 2>&1 || git remote add origin git@github.com:qianfanshen/meshforge.git
git push -u origin main

npm run build:pages
cd dist
rm -rf .git
git init -b gh-pages -q
git add -A
git commit -q -m "deploy"
git push -f git@github.com:qianfanshen/meshforge.git gh-pages
rm -rf .git
cd ..

echo ""
echo "✅ 代码与构建产物已推送。"
echo "最后一步(只需一次): GitHub 仓库 Settings → Pages → Source 选 gh-pages 分支 /(root)"
echo "几分钟后在线地址: https://qianfanshen.github.io/meshforge/"
