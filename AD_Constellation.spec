# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files


project_dir = Path(SPECPATH)
setup_icon_file = project_dir / 'installer' / 'assets' / 'setup_icon.ico'
runtime_hook_file = project_dir / 'hooks' / 'rth_torch_dll_path.py'


def filter_collected_files(entries, excluded_names):
    filtered = []
    excluded_names = {name.lower() for name in excluded_names}

    for entry in entries:
        source_path = Path(entry[0])
        parts = {part.lower() for part in source_path.parts}

        if parts.intersection(excluded_names):
            continue

        filtered.append(entry)

    return filtered


binaries = []

datas = []

# Only the executable icon belongs to PyInstaller's internal data tree.
# Runtime model and resources directories are copied beside the executable by
# build_release.py so their paths remain installation-relative and transparent.
datas += [(str(setup_icon_file), 'app_assets/installer')]


datas += filter_collected_files(
    collect_data_files('reportlab', include_py_files=False),
    {
        '__pycache__',
        'tests',
        'test',
    },
)

datas += filter_collected_files(
    collect_data_files('torch_geometric', include_py_files=True),
    {
        '__pycache__',
        'tests',
        'test',
        'graphgym',
        'contrib',
        'lightning',
        'model_hub',
    },
)

datas += filter_collected_files(
    collect_data_files('torchgen', include_py_files=True),
    {
        '__pycache__',
        'tests',
        'test',
    },
)

datas += filter_collected_files(
    collect_data_files('torch.testing._internal', include_py_files=True),
    {
        '__pycache__',
        'tests',
        'test',
    },
)

vtk_hiddenimports = [
    'vtkmodules.qt.QVTKRenderWindowInteractor',
    'vtkmodules.util.numpy_support',
    'vtkmodules.vtkCommonCore',
    'vtkmodules.vtkCommonDataModel',
    'vtkmodules.vtkFiltersCore',
    'vtkmodules.vtkFiltersGeneral',
    'vtkmodules.vtkFiltersGeometry',
    'vtkmodules.vtkFiltersModeling',
    'vtkmodules.vtkFiltersPoints',
    'vtkmodules.vtkFiltersSources',
    'vtkmodules.vtkImagingCore',
    'vtkmodules.vtkImagingGeneral',
    'vtkmodules.vtkIOImage',
    'vtkmodules.vtkInteractionStyle',
    'vtkmodules.vtkRenderingCore',
    'vtkmodules.vtkRenderingAnnotation',
    'vtkmodules.vtkRenderingOpenGL2',
    'vtkmodules.vtkRenderingVolume',
    'vtkmodules.vtkRenderingVolumeOpenGL2',
]

hiddenimports = [
    'unittest',

    'app.application',
    'app.splash_process',
    'ui.main_window',
    'services.report_render_process',
    'multiprocessing',
    'multiprocessing.spawn',
    'multiprocessing.popen_spawn_win32',
    'core.config',
    'core.i18n',
    'data.volume_data',
    'visualization.render_presets',
    'utils.vtk_compat',

    'PyQt5.QtCore',
    'PyQt5.QtGui',
    'PyQt5.QtWidgets',
    'PyQt5.QtPrintSupport',
    'PyQt5.QtOpenGL',

    *vtk_hiddenimports,

    'torch',
    'torch.nn',
    'torch.nn.functional',
    'torch.serialization',
    'torch.distributed',
    'torch.distributed.distributed_c10d',
    'torch._export',
    'torch._export.utils',
    'torch.testing',
    'torch.testing._internal',
    'torchgen',

    'torch_geometric',
    'torch_geometric.typing',
    'torch_geometric.utils',
    'torch_geometric.nn',
    'torch_geometric.nn.conv',
    'torch_geometric.nn.conv.gcn_conv',
    'torch_geometric.nn.conv.gat_conv',
    'torch_geometric.nn.conv.gatv2_conv',
    'torch_geometric.nn.pool',
    'torch_geometric.nn.pool.glob',

    'numpy',
    'pandas',

    'sklearn',
    'sklearn.base',
    'sklearn.pipeline',
    'sklearn.preprocessing',
    'sklearn.decomposition',
    'sklearn.ensemble',
    'sklearn.svm',
    'sklearn.linear_model',
    'sklearn.neighbors',
    'sklearn.metrics',
    'sklearn.tree',
    'sklearn.cluster',
    'sklearn.impute',
    'sklearn.compose',

    'scipy',
    'scipy.sparse',
    'scipy.spatial',
    'scipy.stats',
    'scipy.linalg',
    'scipy.ndimage',

    'statsmodels.stats.multitest',

    'nibabel',
    'nibabel.orientations',

    'SimpleITK',
    'pydicom',
    'openpyxl',
    'joblib',
    'requests',

    'reportlab',
    'reportlab.lib',
    'reportlab.lib.colors',
    'reportlab.pdfbase',
    'reportlab.pdfbase.cidfonts',
    'reportlab.pdfgen',
    'reportlab.platypus',
]


excludes = [
    'CAT12',
    '.idea',
    '__pycache__',

    'vtk',
    'vtkmodules.all',
    'vtkmodules.vtkRenderingMatplotlib',
    'vtkmodules.vtkRenderingVR',
    'vtkmodules.vtkRenderingVRModels',
    'vtkmodules.vtkWebCore',
    'vtkmodules.vtkWebGLExporter',
    'vtkmodules.vtkIOExportPDF',
    'vtkmodules.vtkIOExportGL2PS',
    'vtkmodules.vtkTestingRendering',
    'vtkmodules.vtkTestingSerialization',

    'PySide6',
    'PySide2',
    'PyQt6',

    'matplotlib',
    'matplotlib.tests',

    'tensorflow',
    'tensorflow_intel',
    'tensorflow_estimator',
    'tensorflow_probability',
    'tf_keras',
    'tensorboard',
    'keras',
    'keras_preprocessing',

    'jax',
    'jaxlib',
    'flax',
    'optax',
    'openvino',
    'dask',
    'distributed',

    'torch._dynamo',
    'torch._inductor',
    'torch.utils.tensorboard',
    'functorch',

    'torchvision',
    'torchaudio',
    'torchtext',
    'torchao',
    'triton',
    'xformers',
    'bitsandbytes',

    'transformers',
    'datasets',
    'tokenizers',
    'sentencepiece',
    'accelerate',
    'huggingface_hub',
    'safetensors',

    'spacy',
    'thinc',
    'srsly',
    'nltk',
    'emoji',

    'torch_geometric.graphgym',
    'torch_geometric.contrib',
    'torch_geometric.data.lightning',
    'torch_geometric.nn.model_hub',
    'pytorch_lightning',
    'lightning',
    'lightning_fabric',
    'yacs',

    'IPython',
    'ipykernel',
    'ipywidgets',
    'jupyter',
    'jupyter_client',
    'jupyter_core',
    'jupyterlab',
    'notebook',
    'nbformat',
    'nbclient',
    'nbconvert',
    'qtconsole',
    'zmq',
    'traitlets',

    'pytest',

    'tkinter',
    '_tkinter',
    'tcl',
    'tk',

    'pygame',

    'numpy.tests',
    'scipy.tests',
    'pandas.tests',
    'sklearn.tests',
]

runtime_hooks = [str(runtime_hook_file)] if runtime_hook_file.exists() else []

if not setup_icon_file.exists():
    raise FileNotFoundError(f'Standard Windows setup icon file does not exist: {setup_icon_file}')

a = Analysis(
    ['main.py'],
    pathex=[str(project_dir)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={
        'matplotlib': {
            'backends': [],
        },
    },
    runtime_hooks=runtime_hooks,
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='AD_Constellation',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(setup_icon_file),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='AD_Constellation_v2_1',
)
