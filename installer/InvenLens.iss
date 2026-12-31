#ifndef AppVersion
  #define AppVersion "1.0.2"
#endif

#define AppName "InvenLens"
#define AppExeName "InvenLens.exe"

[Setup]
AppId={{2957FDFC-9396-4779-B830-385A81750585}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=InvenLens
DefaultDirName={autopf}\InvenLens
DefaultGroupName=InvenLens
DisableProgramGroupPage=yes
DisableReadyPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
UninstallDisplayName=InvenLens
UninstallDisplayIcon={app}\{#AppExeName}
OutputDir=..\dist\installer
OutputBaseFilename=InvenLens-Setup-{#AppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
SetupIconFile=..\frontend\static\icons\invenlens.ico
WizardSmallImageFile=..\frontend\static\icons\invenlens-installer-55.bmp
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
CloseApplicationsFilter=InvenLens.exe
RestartApplications=no
SetupLogging=yes
UsePreviousAppDir=no
LicenseFile=..\LICENSE-AGPL-3.0.txt

[Messages]
WizardPreparing=Preparing InvenLens
WelcomeLabel1=Welcome to InvenLens
WelcomeLabel2=This wizard will guide you through installing InvenLens {#AppVersion}. Your models, documents, Knowledge libraries and chats remain in your Windows user profile.
PreparingDesc=Setup is preparing to install InvenLens on your computer.
WizardInstalling=Installing InvenLens
InstallingLabel=Please wait while Setup installs InvenLens on your computer.
FinishedHeadingLabel=InvenLens installation is complete
FinishedLabel=Setup has finished installing InvenLens. You can launch it using the installed shortcuts.
FinishedLabelNoIcons=Setup has finished installing InvenLens on your computer.

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"
Name: "startmenuicon"; Description: "Create a Start Menu shortcut"; GroupDescription: "Additional shortcuts:"

[InstallDelete]
; PyInstaller's onedir runtime is self-contained in _internal. Remove the old
; runtime on upgrade so DLLs/modules removed in newer releases do not linger.
; No executable-adjacent or former-product model folders are searched by the application.
Type: filesandordirs; Name: "{app}\_internal"

; User data is intentionally not created by Setup. In an all-users install,
; {localappdata} belongs to the account running the elevated installer. run.py
; creates the folders at first launch under each Windows user's own profile.
[Files]
Source: "..\dist\InvenLens\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\InvenLens"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Tasks: startmenuicon
Name: "{autodesktop}\InvenLens"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "Launch InvenLens"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[Code]
var
  ShouldDeleteUserData: Boolean;
  ShouldAskAboutUserData: Boolean;
  InstallSummaryHeading: TNewStaticText;
  InstallSummaryText: TNewStaticText;

procedure UpdateInstallSummary;
var
  InstallModeText: String;
begin
  if IsAdminInstallMode then
    InstallModeText := 'All users'
  else
    InstallModeText := 'Current user';

  InstallSummaryText.Caption :=
    'Installation mode: ' + InstallModeText + #13#10 +
    'Destination: ' + WizardDirValue + #13#10 + #13#10 +
    'Click Install to begin installing InvenLens with these settings.';
end;

procedure InitializeWizard;
begin
  { Height of the native Additional Tasks checkbox area. Two task rows need
    about 44 scaled pixels; 64 leaves a little breathing room and avoids a
    vertical scrollbar. Increase this value if more shortcut tasks are added. }
  WizardForm.TasksList.Height := ScaleY(96);

  InstallSummaryHeading := TNewStaticText.Create(WizardForm);
  InstallSummaryHeading.Parent := WizardForm.TasksList.Parent;
  InstallSummaryHeading.Left := WizardForm.TasksList.Left;
  InstallSummaryHeading.Top := WizardForm.TasksList.Top + WizardForm.TasksList.Height + ScaleY(12);
  InstallSummaryHeading.Width := WizardForm.TasksList.Width;
  InstallSummaryHeading.Height := ScaleY(22);
  InstallSummaryHeading.AutoSize := False;
  InstallSummaryHeading.Caption := 'Installation summary';
  InstallSummaryHeading.Font.Assign(WizardForm.Font);
  InstallSummaryHeading.Font.Style := [fsBold];

  InstallSummaryText := TNewStaticText.Create(WizardForm);
  InstallSummaryText.Parent := WizardForm.TasksList.Parent;
  InstallSummaryText.Left := WizardForm.TasksList.Left;
  InstallSummaryText.Top := InstallSummaryHeading.Top + InstallSummaryHeading.Height + ScaleY(2);
  InstallSummaryText.Width := WizardForm.TasksList.Width;
  InstallSummaryText.Height := ScaleY(88);
  InstallSummaryText.AutoSize := False;
  InstallSummaryText.WordWrap := True;
  InstallSummaryText.Font.Assign(WizardForm.Font);
  UpdateInstallSummary;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID = wpSelectTasks then
  begin
    UpdateInstallSummary;
    WizardForm.NextButton.Caption := SetupMessage(msgButtonInstall);
  end
  else if CurPageID <> wpFinished then
    WizardForm.NextButton.Caption := SetupMessage(msgButtonNext);
end;

function HasCommandLineParameter(const Parameter: String): Boolean;
var
  Index: Integer;
begin
  Result := False;
  for Index := 1 to ParamCount do
  begin
    if CompareText(ParamStr(Index), Parameter) = 0 then
    begin
      Result := True;
      Exit;
    end;
  end;
end;

function InitializeUninstall(): Boolean;
var
  UserDataPath: String;
begin
  Result := True;
  UserDataPath := ExpandConstant('{localappdata}\InvenLens');
  ShouldDeleteUserData := HasCommandLineParameter('/DELETEUSERDATA');

  { Decide whether to ask now, but defer the prompt until Inno has created
    the uninstall progress form. Showing a modal prompt before that form
    exists can leave the actual uninstaller window behind other windows. }
  ShouldAskAboutUserData :=
    (not ShouldDeleteUserData) and
    (not HasCommandLineParameter('/SILENT')) and
    (not HasCommandLineParameter('/VERYSILENT')) and
    DirExists(UserDataPath);
end;

function SetForegroundWindow(hWnd: HWND): BOOL;
  external 'SetForegroundWindow@user32.dll stdcall';

procedure InitializeUninstallProgressForm();
var
  UserDataPath: String;
begin
  if ShouldAskAboutUserData then
  begin
    UserDataPath := ExpandConstant('{localappdata}\InvenLens');

    { The default action is to uninstall the application but keep user data.
      Only an explicit Yes starts the separate, destructive confirmation. }
    ShouldDeleteUserData := MsgBox(
      'Do you also want to delete all InvenLens user data?'
      + #13#10 + #13#10
      + 'Yes: uninstall InvenLens and delete downloaded models, Knowledge libraries, imported files, chats, settings and logs.'
      + #13#10
      + 'No: uninstall InvenLens only and KEEP all user data.'
      + #13#10 + #13#10
      + 'User data folder:' + #13#10 + UserDataPath,
      mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES;

    if ShouldDeleteUserData then
      ShouldDeleteUserData := MsgBox(
        'PERMANENTLY DELETE all InvenLens user data?'
        + #13#10 + #13#10
        + 'This includes downloaded models, Knowledge libraries, imported documents, chats, settings and logs.'
        + #13#10 + #13#10
        + 'This action cannot be undone.'
        + #13#10 + UserDataPath,
        mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES;
  end;

  { The prompt is now owned by the initialized uninstaller. Restore the
    progress form after the modal dialog closes so it cannot remain behind. }
  UninstallProgressForm.Show;
  UninstallProgressForm.BringToFront;
  SetForegroundWindow(UninstallProgressForm.Handle);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  UserDataPath: String;
begin
  if (CurUninstallStep = usPostUninstall) and ShouldDeleteUserData then
  begin
    UserDataPath := ExpandConstant('{localappdata}\InvenLens');
    if DirExists(UserDataPath) then
    begin
      if not DelTree(UserDataPath, True, True, True) then
      begin
        MsgBox(
          'InvenLens was uninstalled, but some user data could not be removed.'
          + #13#10 + 'You can remove this folder manually:'
          + #13#10 + UserDataPath,
          mbError, MB_OK);
      end;
    end;
  end;
end;
