#!/bin/sh
cd "$(dirname "$0")"
printf "资料文件夹路径（回车=只用已有知识库）: "; read ROOT
printf "训练几代（回车=20）: "; read GENS
[ -z "$GENS" ] && GENS=20
if [ -z "$ROOT" ]; then ./E-IO quick --generations "$GENS"; else ./E-IO quick --roots "$ROOT" --generations "$GENS"; fi
