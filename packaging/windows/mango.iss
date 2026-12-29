; Inno Setup 6 installer manifest for Mango (Windows x86_64)
; Invoked by scripts/release-windows.ps1:
;   iscc /DAppVersion=0.3.0 /DStageDir=... /DOutputDir=... /DIconFile=... packaging\windows\mango.iss

#ifndef AppVersion
  #define AppVersion "0.3.0"
#endif

[Setup]
AppId={{7F6C4B21-6E8B-4A9E-9D31-9E5548F6B3A1}
AppName=Mango
AppVersion={#AppVersion}
AppVerName=Mango {#AppVersion}
AppPublisher=Abdullah73k
AppPublisherURL=https://github.com/Abdullah73k/mango
AppSupportURL=https://github.com/Abdullah73k/mango/issues
DefaultDirName={autopf}\Mango
DefaultGroupName=Mango
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ChangesEnvironment=yes
OutputDir={#OutputDir}
OutputBaseFilename=Mango-{#AppVersion}-windows-x86_64-setup
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\mango.exe
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "addtopath"; Description: "Add Mango to PATH (for terminal commands)"; GroupDescription: "Additional tasks:"

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Mango"; Filename: "{app}\mango.exe"
Name: "{autodesktop}\Mango"; Filename: "{app}\mango.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\mango.exe"; Description: "{cm:LaunchProgram,Mango}"; Flags: nowait postinstall skipifsilent

[Registry]
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Tasks: addtopath; Check: NeedsAddPath(ExpandConstant('{app}'))

[Code]
function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + Uppercase(Param) + ';', ';' + Uppercase(OrigPath) + ';') = 0;
end;
