r"""Build the official AD Constellation Windows installer from the clean publication tree.

Run ``python build_official_release.py`` from the project root. Configuration is
read from environment variables so the build has one stable entry point:

``AD_CONSTELLATION_VC_REDIST``
    Full path to ``VC_redist.x64.exe``. When unset, the script checks the current
    user's Downloads directory.

``AD_CONSTELLATION_RELEASE_DIR``
    Optional installer output directory. The default is ``release`` in the
    project root.

``AD_CONSTELLATION_SKIP_APP_BUILD``
    Set to ``1`` only when the existing ``dist`` tree has already been built and
    validated.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
APP_NAME = 'AD Constellation'
APP_VERSION = '2.1'
APP_FOLDER_NAME = 'AD_Constellation_v2_1'
APP_EXE_NAME = 'AD_Constellation.exe'
SETUP_EXE_NAME = 'AD_Constellation_v2_1_Setup.exe'

DIST_APP_DIR = PROJECT_DIR / 'dist' / APP_FOLDER_NAME
APP_EXE = DIST_APP_DIR / APP_EXE_NAME
INSTALLER_DIR = PROJECT_DIR / 'installer'
INSTALLER_ASSET_DIR = INSTALLER_DIR / 'assets'
GENERATED_INSTALLER_DIR = PROJECT_DIR / 'build' / 'generated_installer'
GENERATED_ISS = GENERATED_INSTALLER_DIR / 'AD_Constellation_v2_1.generated.iss'
DEFAULT_RELEASE_DIR = PROJECT_DIR / 'release'

REQUIRED_DIST_PATHS = (
    APP_EXE,
    DIST_APP_DIR / '_internal',
    DIST_APP_DIR / 'model' / 'pmci_smci',
    DIST_APP_DIR / 'resources' / 'logo' / 'logo.png',
    DIST_APP_DIR / 'resources' / 'logo' / 'splash.png',
    DIST_APP_DIR / '_internal' / 'app_assets' / 'installer' / 'setup_icon.ico',
)

REQUIRED_INSTALLER_ASSETS = (
    INSTALLER_ASSET_DIR / 'setup_icon.ico',
    INSTALLER_ASSET_DIR / 'wizard_header.png',
    INSTALLER_ASSET_DIR / 'wizard_large.png',
)


def print_section(title: str) -> None:
    print('\n' + '=' * 72)
    print(title)
    print('=' * 72)


def run_command_live(command: list[str], title: str, cwd: Path | None = None) -> None:
    print_section(title)
    print('执行命令：')
    print(' '.join(command))
    print()

    process = subprocess.Popen(
        command,
        cwd=str(cwd or PROJECT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding='utf-8',
        errors='replace',
        bufsize=1,
    )

    last_output_time = time.monotonic()
    stop_event = threading.Event()

    def heartbeat() -> None:
        nonlocal last_output_time
        counter = 1
        while not stop_event.wait(20):
            if time.monotonic() - last_output_time >= 20:
                print(f'[仍在运行] {title} 已连续 20 秒没有新日志... ({counter})', flush=True)
                counter += 1

    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    heartbeat_thread.start()

    assert process.stdout is not None
    try:
        for line in process.stdout:
            last_output_time = time.monotonic()
            print(line, end='', flush=True)
    finally:
        stop_event.set()
        heartbeat_thread.join(timeout=1)

    return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def resolve_redist_path() -> Path:
    """Locate the Microsoft Visual C++ Redistributable without fixed drive paths."""
    env_value = os.environ.get('AD_CONSTELLATION_VC_REDIST')
    candidates = [
        Path(env_value).expanduser() if env_value else None,
        Path.home() / 'Downloads' / 'VC_redist.x64.exe',
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        '未找到 VC_redist.x64.exe。请将其放入当前用户的 Downloads 目录，'
        '或设置环境变量 AD_CONSTELLATION_VC_REDIST。'
    )


def resolve_release_dir() -> Path:
    env_value = os.environ.get('AD_CONSTELLATION_RELEASE_DIR')
    return Path(env_value).expanduser().resolve() if env_value else DEFAULT_RELEASE_DIR


def should_build_application() -> bool:
    return os.environ.get('AD_CONSTELLATION_SKIP_APP_BUILD', '').strip() != '1'


def find_iscc() -> Path:
    env_candidates = [
        os.environ.get('INNO_ISCC'),
        os.environ.get('INNO_SETUP_ISCC'),
    ]
    path_candidate = shutil.which('ISCC.exe') or shutil.which('ISCC')
    program_files_x86 = Path(os.environ.get('ProgramFiles(x86)') or 'C:/Program Files (x86)')
    program_files = Path(os.environ.get('ProgramFiles') or 'C:/Program Files')
    normal_candidates = [
        path_candidate,
        program_files_x86 / 'Inno Setup 6' / 'ISCC.exe',
        program_files / 'Inno Setup 6' / 'ISCC.exe',
    ]

    for candidate in [*env_candidates, *normal_candidates]:
        if candidate and Path(candidate).is_file():
            return Path(candidate).resolve()

    raise FileNotFoundError(
        '未找到 Inno Setup 6 的 ISCC.exe。请安装 Inno Setup 6，'
        '或设置环境变量 INNO_ISCC。'
    )


def validate_release_tree() -> None:
    print_section('校验 dist 正式版目录')
    missing = [path for path in REQUIRED_DIST_PATHS if not path.exists()]
    if missing:
        raise FileNotFoundError(
            '正式版 dist 缺少必要文件或目录：\n' + '\n'.join(str(path) for path in missing)
        )

    print(f'dist 目录通过：{DIST_APP_DIR}')


def validate_installer_inputs(redist_path: Path) -> None:
    print_section('校验安装包输入文件')
    missing_assets = [path for path in REQUIRED_INSTALLER_ASSETS if not path.is_file()]
    if missing_assets:
        raise FileNotFoundError(
            '安装器素材缺失：\n' + '\n'.join(str(path) for path in missing_assets)
        )
    if not redist_path.is_file():
        raise FileNotFoundError(f'VC++ Runtime 文件不存在：{redist_path}')
    print(f'VC++ Runtime：{redist_path}')
    print(f'安装器素材：{INSTALLER_ASSET_DIR}')


def quote_inno_path(path: Path) -> str:
    return str(path.resolve())


def write_generated_inno_script(redist_path: Path, release_dir: Path) -> Path:
    print_section('生成 Inno Setup 脚本')
    release_dir.mkdir(parents=True, exist_ok=True)
    GENERATED_INSTALLER_DIR.mkdir(parents=True, exist_ok=True)

    setup_icon = INSTALLER_ASSET_DIR / 'setup_icon.ico'
    wizard_large = INSTALLER_ASSET_DIR / 'wizard_large.png'

    iss_text = textwrap.dedent(
        f"""
        ; Auto-generated by build_official_release.py.

        #define MyAppName "{APP_NAME}"
        #define MyAppPublisher "AD Constellation"
        #define MyAppVersion "{APP_VERSION}"
        #define MyAppExeName "{APP_EXE_NAME}"
        #define MyBuildRoot "{quote_inno_path(DIST_APP_DIR)}"
        #define MyRedistExe "{quote_inno_path(redist_path)}"
        #define MySetupIcon "{quote_inno_path(setup_icon)}"
        #define MyWizardLarge "{quote_inno_path(wizard_large)}"

        [Setup]
        AppId={{{{AD42C673-1DB9-4DF8-BE33-1A762BC95F21}}
        AppName={{#MyAppName}}
        AppVersion={{#MyAppVersion}}
        AppPublisher={{#MyAppPublisher}}
        DefaultDirName={{autopf}}\\{APP_FOLDER_NAME}
        AppendDefaultDirName=yes
        DisableDirPage=no
        DefaultGroupName=AD Constellation
        DisableProgramGroupPage=no
        AllowNoIcons=yes
        OutputDir={quote_inno_path(release_dir)}
        OutputBaseFilename=AD_Constellation_v2_1_Setup
        SetupIconFile={{#MySetupIcon}}
        WizardImageFile={{#MyWizardLarge}}
        UninstallDisplayIcon={{app}}\\{{#MyAppExeName}}
        Compression=lzma2
        SolidCompression=yes
        ArchitecturesAllowed=x64compatible
        ArchitecturesInstallIn64BitMode=x64compatible
        PrivilegesRequired=admin
        WizardStyle=modern

        [Languages]
        Name: "english"; MessagesFile: "compiler:Default.isl"

        [Tasks]
        Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"; Flags: checkedonce

        [Files]
        Source: "{{#MyBuildRoot}}\\*"; DestDir: "{{app}}"; Flags: ignoreversion recursesubdirs createallsubdirs
        Source: "{{#MyRedistExe}}"; DestDir: "{{tmp}}"; DestName: "VC_redist.x64.exe"; Flags: deleteafterinstall

        [Dirs]
        Name: "{{app}}\\settings"; Permissions: users-modify
        Name: "{{app}}\\resources\\examples"; Permissions: users-modify
        Name: "{{app}}\\CAT12"; Permissions: users-modify

        [Icons]
        Name: "{{group}}\\AD Constellation"; Filename: "{{app}}\\{{#MyAppExeName}}"; WorkingDir: "{{app}}"
        Name: "{{autodesktop}}\\AD Constellation"; Filename: "{{app}}\\{{#MyAppExeName}}"; WorkingDir: "{{app}}"; Tasks: desktopicon

        [Run]
        Filename: "{{tmp}}\\VC_redist.x64.exe"; Parameters: "/install /quiet /norestart"; StatusMsg: "Installing Microsoft Visual C++ Runtime..."; Flags: waituntilterminated
        Filename: "{{app}}\\{{#MyAppExeName}}"; Description: "Launch AD Constellation"; Flags: nowait postinstall skipifsilent

        """
    ).strip() + '\n'

    GENERATED_ISS.write_text(iss_text, encoding='utf-8')
    print(f'已生成：{GENERATED_ISS}')
    return GENERATED_ISS


def run_application_build() -> None:
    run_command_live([sys.executable, '-m', 'PyInstaller', '--noconfirm', 'AD_Constellation.spec'], 'Build desktop application')
    shutil.copytree(PROJECT_DIR / 'model', DIST_APP_DIR / 'model', dirs_exist_ok=True)
    shutil.copytree(PROJECT_DIR / 'resources' / 'logo', DIST_APP_DIR / 'resources' / 'logo', dirs_exist_ok=True)


def run_inno_compiler(iscc_path: Path, iss_path: Path) -> None:
    run_command_live([str(iscc_path), str(iss_path)], '编译 Inno Setup 安装包', cwd=PROJECT_DIR)


def main() -> int:
    redist_path = resolve_redist_path()
    release_dir = resolve_release_dir()

    print_section('AD Constellation 正式安装包构建')
    print(f'项目目录：{PROJECT_DIR}')
    print(f'VC++ Runtime：{redist_path}')
    print(f'安装包输出目录：{release_dir}')

    if should_build_application():
        run_application_build()

    validate_release_tree()
    validate_installer_inputs(redist_path)
    iscc_path = find_iscc()
    print(f'Inno Setup 编译器：{iscc_path}')

    iss_path = write_generated_inno_script(redist_path, release_dir)
    run_inno_compiler(iscc_path, iss_path)

    output = release_dir / SETUP_EXE_NAME
    if not output.is_file():
        raise FileNotFoundError(f'安装包未生成：{output}')

    print_section('完成')
    print(f'安装包生成成功：{output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
