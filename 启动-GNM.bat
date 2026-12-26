@echo off
REM 双击我：打开一个已配好 GNM 环境的 PowerShell 窗口（工作目录 = 仓库根）
chcp 65001 >nul
powershell.exe -NoExit -NoProfile -ExecutionPolicy Bypass -Command ". 'C:\002data\002gitdata\gnm\gnm-env.ps1'"
