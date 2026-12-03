# -*- mode: python ; coding: utf-8 -*-
a = Analysis(
    ['../windows_client/face_swap_client.py'],
    hiddenimports=['PIL._tkinter_finder'],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='DeepCam',
          console=False, argv_emulation=False, target_arch='arm64')
coll = COLLECT(exe, a.binaries, a.datas, name='DeepCam')
app = BUNDLE(
    coll,
    name='DeepCam.app',
    bundle_identifier='com.deepcam.client',
    info_plist={
        'CFBundleDisplayName': 'DeepCam',
        'CFBundleShortVersionString': '1.0.0',
        'NSCameraUsageDescription': 'DeepCam 需要使用摄像头采集画面并推流到换脸服务器。',
        'NSMicrophoneUsageDescription': 'DeepCam 不录制音频。',
        'NSLocalNetworkUsageDescription': 'DeepCam 需要访问局域网内的换脸服务器（API 与 RTSP 推拉流）。',
        'NSHighResolutionCapable': True,
        'LSMinimumSystemVersion': '12.0',
    },
)
