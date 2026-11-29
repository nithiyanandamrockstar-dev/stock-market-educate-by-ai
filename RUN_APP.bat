@echo off
title STOCK MARKET EDUCATE BY AI
cd /d "%~dp0"
echo ===================================================
echo   STOCK MARKET EDUCATE BY AI
echo   Starting local server...
echo ===================================================
echo.
"C:\Users\NIthi\AppData\Local\Programs\Python\Python311\python.exe" -m streamlit run app.py
pause
