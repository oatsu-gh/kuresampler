"""kuresampler の smoke test (CPU, vocoder model なし)。"""

import importlib
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import convert
import util

MODULES = [
    'convert',
    'util',
    'resampler',
    'wavtool',
    'unified_engine',
    'uhacker',
    'server_resampler',
    'kuresampler',
]


@pytest.fixture(autouse=True)
def _chdir_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # PyUtauCli や PyRwu がカレントディレクトリに log.txt 等を書き出すため
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize('name', MODULES)
def test_import(name: str) -> None:
    importlib.import_module(name)


def test_util_helpers() -> None:
    assert util.str2float('480@120') == pytest.approx(500.0)
    assert util.str2float('480@120+10.5') == pytest.approx(510.5)
    assert util.str2float('480@120-10') == pytest.approx(490.0)
    assert util.round_by_frame(12.4, 5) == 10
    assert float(util.round_by_frame_decimal(12.5, 5)) == 10.0


def test_world_nnsvs_roundtrip(tmp_path: Path) -> None:
    wav_path = tmp_path / 'sine.wav'
    util.generate_wavefile(wav_path, freq=220, duration=0.5)
    waveform, in_sr, sr = convert.wavfile_to_waveform(wav_path, target_sample_rate=48000)
    assert (in_sr, sr) == (44100, 48000)
    f0, sp, ap = convert.waveform_to_world(waveform, sr, f0_extractor='dio')
    mgc, lf0, vuv, bap = convert.world_to_nnsvs(f0, sp, ap, sr)
    assert mgc.shape == (len(f0), 60)
    _, sp_2, ap_2 = convert.nnsvs_to_world(mgc, lf0, vuv, bap, sr)
    assert sp_2.shape == sp.shape
    assert ap_2.shape == ap.shape
    out = convert.world_to_waveform(f0, sp_2, ap_2, sr)
    assert np.isfinite(out).all()
    out_path = tmp_path / 'out.wav'
    convert.waveform_to_wavfile(out, out_path, sr, 44100)
    assert sf.info(out_path).samplerate == 44100


def test_resampler_and_wavtool_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from resampler import main_resampler

    in_path = tmp_path / 'in.wav'
    out_path = tmp_path / 'out.wav'
    # PyRwu は整数 PCM の wav のみ読める
    t = np.arange(44100) / 44100
    sf.write(in_path, 0.5 * np.sin(2 * np.pi * 220 * t), 44100, subtype='PCM_16')
    args = [str(in_path), str(out_path), 'A3', '100', '', '0', '500', '100', '0', '100', '0']
    main_resampler([*args, '!120', 'AA'])
    assert out_path.exists()

    from wavtool import main_wavtool

    mix_path = tmp_path / 'mix.wav'
    argv = ['wavtool.py', str(mix_path), str(out_path), '0', '480@120+0', '0', '5', '35']
    monkeypatch.setattr('sys.argv', [*argv, '0', '100', '100', '0'])
    main_wavtool()
    assert mix_path.exists()


def test_uhacker_parse_temp_bat(tmp_path: Path) -> None:
    import uhacker

    helper = tmp_path / 'temp_helper.bat'
    helper.write_text(
        '@if exist %temp% goto A\n'
        '@if exist "%cachedir%\\%9_*.wav" del "%cachedir%\\%9_*.wav"\n'
        '@"%resamp%" %1 %temp% %2 %vel% %flag% %5 %6 %7 %8 %params%\n'
        ':A\n'
        '@"%tool%" "%output%" %temp% %stp% %3 %env%\n',
        encoding='cp932',
    )
    temp_bat = tmp_path / 'temp.bat'
    temp_bat.write_text(
        f'@set helper={helper}\n'
        '@set cachedir=cache\n'
        '@set output=out.wav\n'
        '@set tool=wavtool.exe\n'
        '@set resamp=resampler.exe\n'
        '@set stp=0\n'
        '@set vel=100\n'
        '@set temp=temp_note.wav\n'
        '@set flag=g0\n'
        '@set params=100 0 !120 AA\n'
        '@set env=0 5 35 0 100 100 0\n'
        '@call %helper% "a.wav" A4 480@120+10 0 500 100 0 1_a\n',
        encoding='cp932',
    )
    variables, resamp_cmds, tool_cmds = uhacker.parse_temp_bat(temp_bat)
    assert variables['vel'] == '100'
    assert resamp_cmds[0][:3] == ['resampler.exe', 'a.wav', 'temp_note.wav']
    assert tool_cmds[0][:3] == ['wavtool.exe', 'out.wav', 'temp_note.wav']


def test_server_split_arguments() -> None:
    from server_resampler import split_arguments

    assert split_arguments('a.wav,b.wav,A4') == ['a.wav', 'b.wav', 'A4']
