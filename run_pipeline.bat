@echo off
cd /d "C:\Users\brett\Auckland Transport Project\Auckland Transport Internship\AT-Delay-Prophet"
python pipeline.py --once >> data\pipeline_log.txt 2>&1
