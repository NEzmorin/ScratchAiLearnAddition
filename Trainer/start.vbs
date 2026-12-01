Option Explicit

Dim fso, shell, appDir, pythonw, mainScript

Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

appDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonw = fso.BuildPath(appDir, ".venv\Scripts\pythonw.exe")
mainScript = fso.BuildPath(appDir, "main.py")

If Not fso.FileExists(pythonw) Then
    shell.Popup "Среда приложения ещё не установлена." & vbCrLf & _
        "Один раз запусти install.bat и дождись завершения установки.", _
        0, "Non's Studio", 48
    WScript.Quit 1
End If

If Not fso.FileExists(mainScript) Then
    shell.Popup "Не найден main.py в папке Trainer.", 0, "Non's Studio", 16
    WScript.Quit 1
End If

shell.CurrentDirectory = appDir
shell.Run """" & pythonw & """ """ & mainScript & """", 0, False
