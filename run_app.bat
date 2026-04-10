@echo off
echo Compiling and starting the Stock Prediction Dashboard...
call venv\Scripts\activate.bat
python -m streamlit run app.py --server.port 8501
pause
