; Fabiocolor Deflicker - Inno Setup script
; Installs the OFX effect for all OFX hosts and, optionally, the command line.
; Build from the repository root with installers\win\build_installer.ps1, or:
;   iscc /DMyAppVersion=1.1.0 /DBundleDir=<FabiocolorDeflicker.ofx.bundle> /DCliDir=<extracted CLI folder> installers\win\FabiocolorDeflicker.iss
; Requires Inno Setup 6: https://jrsoftware.org/isinfo.php

#define MyAppName "Fabiocolor Deflicker"
#ifndef MyAppVersion
#define MyAppVersion "1.1.0"
#endif
#ifndef BundleDir
#define BundleDir "..\..\dist\FabiocolorDeflicker.ofx.bundle"
#endif
#ifndef CliDir
#define CliDir "..\..\dist\FabiocolorDeflickerCLI-windows-x64"
#endif
#ifndef OutputDir
#define OutputDir ".."
#endif
#define MyAppId "6E3C9A52-1B7D-4F0E-A8D4-3C2B9F71E5A6"
#define BundleName "FabiocolorDeflicker.ofx.bundle"

[Setup]
AppId={{{#MyAppId}}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher=Fabio Color
AppPublisherURL=https://github.com/fabiocolor/fabiocolor-deflicker
; {app} holds the uninstaller, the licence and the command line; the effect goes to the OFX folder.
DefaultDirName={commonpf64}\{#MyAppName}
DisableDirPage=yes
DisableProgramGroupPage=yes
UsePreviousAppDir=no
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputBaseFilename=FabiocolorDeflicker-Setup-{#MyAppVersion}
OutputDir={#OutputDir}
Compression=lzma2
SolidCompression=yes
UninstallDisplayName={#MyAppName}
LicenseFile=..\..\LICENSE
ChangesEnvironment=yes

[Types]
Name: "full"; Description: "OFX effect and command line"
Name: "plugin"; Description: "OFX effect only"

[Components]
Name: "plugin"; Description: "OFX effect (DaVinci Resolve, Nuke and other OFX hosts)"; Types: full plugin; Flags: fixed
Name: "cli"; Description: "Command line (fabiocolor-deflicker), added to the PATH"; Types: full

[Files]
Source: "..\..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
Source: "{#BundleDir}\*"; DestDir: "{commoncf64}\OFX\Plugins\{#BundleName}"; Components: plugin; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#CliDir}\*"; DestDir: "{app}\cli"; Components: cli; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; Replace the whole bundle and command line on upgrade.
Type: filesandordirs; Name: "{commoncf64}\OFX\Plugins\{#BundleName}"
Type: filesandordirs; Name: "{app}\cli"

[UninstallDelete]
Type: filesandordirs; Name: "{commoncf64}\OFX\Plugins\{#BundleName}"
Type: filesandordirs; Name: "{app}\cli"

[Code]
const
  EnvKey = 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';

function PathWithout(const Path, Dir: string): string;
var
  Rest, Part: string;
  P: Integer;
begin
  Result := '';
  Rest := Path;
  while Rest <> '' do
  begin
    P := Pos(';', Rest);
    if P > 0 then
    begin
      Part := Copy(Rest, 1, P - 1);
      Rest := Copy(Rest, P + 1, MaxInt);
    end
    else
    begin
      Part := Rest;
      Rest := '';
    end;
    if (Part <> '') and (CompareText(RemoveBackslashUnlessRoot(Part), RemoveBackslashUnlessRoot(Dir)) <> 0) then
    begin
      if Result <> '' then
        Result := Result + ';';
      Result := Result + Part;
    end;
  end;
end;

procedure SetCliOnPath(Add: Boolean);
var
  Path, Dir: string;
begin
  Dir := ExpandConstant('{app}\cli');
  if not RegQueryStringValue(HKLM, EnvKey, 'Path', Path) then
    Path := '';
  Path := PathWithout(Path, Dir);
  if Add then
  begin
    if Path <> '' then
      Path := Path + ';';
    Path := Path + Dir;
  end;
  RegWriteExpandStringValue(HKLM, EnvKey, 'Path', Path);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
    SetCliOnPath(WizardIsComponentSelected('cli'));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
    SetCliOnPath(False);
end;
