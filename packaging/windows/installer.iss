; BlurCue Desktop Windows installer (Inno Setup 6).
; Bundles blurcue-desktop.exe, LGPL FFmpeg DLLs, and (when GPU_PROVIDERS_DIR
; and GPU_RUNTIME_DIR are defined) the ONNX Runtime CUDA provider plus pinned
; CUDA 13 / cuDNN 9 runtime DLLs directly beside blurcue-desktop.exe.
;
; Candidate builds are unsigned for public distribution; Authenticode signing
; status is recorded in the candidate validation summary.

#ifndef VERSION
  #define VERSION "0.1.0"
#endif
#ifndef REVISION
  #define REVISION "dev"
#endif
#ifndef STAGE
  #error "STAGE must be defined (-DSTAGE=...)"
#endif
#ifndef OUT_DIR
  #define OUT_DIR "dist"
#endif
#ifndef OUT_NAME
  #define OUT_NAME "BlurCue-setup"
#endif

[Setup]
AppId={{B4E7C1A2-8D93-4F2E-9A71-3C8F6D4E2B10}}
AppName=BlurCue
AppVersion={#VERSION}
AppVerName=BlurCue {#VERSION}
AppPublisher=BlurCue
AppPublisherURL=https://github.com/tfaehse/BlurCue
DefaultDirName={autopf}\BlurCue
DefaultGroupName=BlurCue
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
OutputDir={#OUT_DIR}
OutputBaseFilename={#OUT_NAME}
; Fast multi-threaded LZMA2 without solid mode keeps CI build times (~2-3 min)
; and RAM usage low while compressing ~2.5 GB of CUDA/cuDNN DLLs under 1.2 GB
; in a single standalone .exe (well under GitHub Release's 2 GiB asset limit).
Compression=lzma2/fast
SolidCompression=no
LZMANumBlockThreads=4
DiskSpanning=no
WizardStyle=modern
UninstallDisplayName=BlurCue {#VERSION}
UninstallDisplayIcon={app}\blurcue-desktop.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#STAGE}\blurcue-desktop.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#STAGE}\*.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#STAGE}\resources\*"; DestDir: "{app}\resources"; Flags: ignoreversion recursesubdirs createallsubdirs

#ifdef GPU_PROVIDERS_DIR
Source: "{#GPU_PROVIDERS_DIR}\*.dll"; DestDir: "{app}"; Flags: ignoreversion
#endif

#ifdef GPU_RUNTIME_DIR
Source: "{#GPU_RUNTIME_DIR}\*.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#GPU_RUNTIME_DIR}\licenses\*"; DestDir: "{app}\resources\licenses\gpu-runtime"; Flags: ignoreversion recursesubdirs createallsubdirs
#endif

#ifdef GPU_NOTICE
Source: "{#GPU_NOTICE}"; DestDir: "{app}\resources\licenses\gpu-runtime"; Flags: ignoreversion
#endif

[Icons]
Name: "{group}\BlurCue"; Filename: "{app}\blurcue-desktop.exe"
Name: "{group}\Uninstall BlurCue"; Filename: "{uninstallexe}"
Name: "{autodesktop}\BlurCue"; Filename: "{app}\blurcue-desktop.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\blurcue-desktop.exe"; Description: "{cm:LaunchProgram,BlurCue}"; Flags: nowait postinstall skipifsilent
