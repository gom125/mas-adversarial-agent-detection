@echo off
setlocal
pushd "%~dp0"
where py >nul 2>&1
if not errorlevel 1 (
    py -3.12 -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        py -3.12 reproduce.py %*
        goto done
    )
    py -3 reproduce.py %*
    goto done
)
python reproduce.py %*
:done
set "MAS_EXIT=%ERRORLEVEL%"
popd
exit /b %MAS_EXIT%
