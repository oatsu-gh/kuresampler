#!/usr/bin/env python3
# Copyright (c) 2025 oatsu
# NOTE: pyworld が型チェックエラーを出すので無視する
# pyright: reportAttributeAccessIssue=none

"""音声まわりのファイルや特徴量を相互変換する。

wavfile  (path)         <-> waveform    (np.ndarray)
waveform (np.ndarray)   <-> world       (f0, sp, ap) # NOTE: Use WORLD
world    (f0, sp, ap)   <-> npzfile     (path)
world    (f0, sp, ap)   <-> nnsvs-world (mgc, lf0, vuv, bap)
nnsvs-world (mgc, lf0, vuv, bap) <-> npzfile (path)
nnsvs-world (mgc, lf0, vuv, bap) <-> waveform (np.ndarray) # NOTE: Use WORLD or GAN vocoder

Notes:
- WORLD特徴量 (non-coded, coded) は常にもとの wav の sample_rate に依存する。

"""

from pathlib import Path

import librosa
import numpy as np
import pyworld
import soundfile as sf
import torch
from nnsvs.gen import predict_waveform
from nnsvs.util import StandardScaler
from omegaconf.dictconfig import DictConfig
from omegaconf.listconfig import ListConfig

# WAV settings ---------------------
DEFAULT_WAV_DTYPE: str = 'float64'
DEFAULT_RESAMPLE_TYPE: str = 'soxr_vhq'  # [soxr_vhq, soxr_hq, kaiser_best] あたりから選ぶとよい。https://librosa.org/doc/0.11.0/generated/librosa.resample.html#librosa-resample
# WORLD settings -------------------
DEFAULT_FRAME_PERIOD: int = 5  # ms
DEFAULT_F0_FLOOR: float = 50.0
DEFAULT_F0_CEIL: float = 2000.0
DEFAULT_D4C_THRESHOLD: float = 0.50  # default: 0.5 (NNSVS default is 0.5, PyRwu default is 0.85.)
# ----------------------------------


def _sanitize_world_features(
    f0: np.ndarray,
    sp: np.ndarray,
    ap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """WORLD特徴量のNaN/Infを除去し、値をクリッピングする。

    Args:
        f0 (np.ndarray): F0 [Hz]
        sp (np.ndarray): Spectral envelope
        ap (np.ndarray): Aperiodicity

    Returns:
        tuple: クリーニング後の (f0, sp, ap)

    """
    # f0 の nan/inf を除去したのちクリッピング
    f0 = np.nan_to_num(f0, nan=0)
    f0 = np.clip(f0, 0, None)

    # sp の nan/inf を除去したのちクリッピング
    sp = np.nan_to_num(sp, nan=0, posinf=1, neginf=0)
    sp = np.clip(sp, np.finfo(sp.dtype).tiny, 1)

    # ap の nan/inf を除去したのちクリッピング
    ap = np.nan_to_num(ap, nan=1)
    ap = np.clip(ap, np.finfo(ap.dtype).tiny, 1)

    return f0, sp, ap


def _validate_npz_path(npz_path: Path) -> None:
    """パスの拡張子が .npz であることを検証する。

    Args:
        npz_path (Path): 検証するパス

    Raises:
        ValueError: パスが .npz 拡張子を持たない場合

    """
    if npz_path.suffix != '.npz':
        msg = 'Path must be .npz file.'
        raise ValueError(msg)


def _resample_waveform(
    waveform: np.ndarray,
    original_sample_rate: int,
    target_sample_rate: int,
    resample_type: str,
) -> np.ndarray:
    """Waveform をリサンプルする。

    Args:
        waveform (np.ndarray): 入力波形
        original_sample_rate (int): 元のサンプリングレート
        target_sample_rate (int): 目標サンプリングレート
        resample_type (str): リサンプリング方法

    Returns:
        np.ndarray: リサンプル後の波形

    """
    return librosa.resample(
        waveform,
        orig_sr=original_sample_rate,
        target_sr=target_sample_rate,
        res_type=resample_type,
    )


def wavfile_to_waveform(
    wav_path: Path | str,
    *,
    target_sample_rate: int | None = None,
    resample_type: str = DEFAULT_RESAMPLE_TYPE,
    dtype: str = DEFAULT_WAV_DTYPE,
) -> tuple[np.ndarray, int, int]:
    """Convert a WAV file to a waveform (numpy array).

    Args:
        wav_path           (Path)    : Path to the WAV file.
        target_sample_rate (int)     : Sample rate for the output waveform.
        dtype              (np.dtype): dtype for the output waveform.
        resample_type      (str)     :
            Resampling method. Select from `res_type` options of `librosa.resample`.
            (recommended: soxr_vhq, soxr_hq, kaiser_best)

    Returns:
        waveform    (np.ndarray): Waveform as a numpy array.
        in_sample_rate     (int): Sample rate of the original audio.
        target_sample_rate (int): Target sample rate of the returning waveform.

    """
    waveform: np.ndarray
    in_sample_rate: int
    # wav ファイル読み込み
    wav_path = Path(wav_path)
    waveform, in_sample_rate = sf.read(wav_path, dtype=dtype)  # ty: ignore[invalid-argument-type]  # dtype は soundfile が対応する文字列
    # target_sample_rate が None の場合は in_sample_rate と同じにする
    if target_sample_rate is None:
        target_sample_rate = in_sample_rate
    # リサンプル
    waveform = _resample_waveform(waveform, in_sample_rate, target_sample_rate, resample_type)
    return waveform, in_sample_rate, target_sample_rate


def waveform_to_wavfile(
    waveform: np.ndarray,
    wav_path: Path | str,
    original_sample_rate: int,
    target_sample_rate: int,
    *,
    resample_type: str = DEFAULT_RESAMPLE_TYPE,
    dtype: str | np.dtype = DEFAULT_WAV_DTYPE,
) -> None:
    """Convert a waveform (numpy array) to a WAV file.

    Args:
        waveform             (np.ndarray): The waveform as a numpy array.
        wav_path             (Path)      : The path to the output WAV file.
        original_sample_rate (int)       : The original sample rate of the audio.
        target_sample_rate   (int)       : The target sample rate for the output WAV file.
        resample_type        (str)       :
            Resampling method. Select from `res_type` options of `librosa.resample`.
            (recommended: soxr_vhq, soxr_hq or kaiser_best)
        dtype                (np.dtype)  : The dtype for the output WAV file.

    """
    waveform = _resample_waveform(
        waveform, original_sample_rate, target_sample_rate, resample_type
    )
    sf.write(wav_path, waveform.astype(dtype), target_sample_rate)


def waveform_to_world(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    frame_period: int = DEFAULT_FRAME_PERIOD,
    f0_extractor: str = 'harvest',
    f0_floor: float = DEFAULT_F0_FLOOR,
    f0_ceil: float = DEFAULT_F0_CEIL,
    d4c_threshold: float = DEFAULT_D4C_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a waveform (numpy array) to WORLD features.

    Args:
        waveform       (np.ndarray): Waveform as a numpy array.
        sample_rate   (int)       : Sample rate of the audio.
        frame_period  (float)     : Frame period in milliseconds.
        f0_extractor  (str)       : F0 extraction method. Select from ["harvest", "dio", "crepe"].
        f0_floor      (float)     : Minimum F0 value.
        f0_ceil       (float)     : Maximum F0 value.
        d4c_threshold (float)     : Threshold for the D4C algorithm.

    Returns:
        f0                (np.ndarray): Fundamental frequency.
        spectral_envelope (np.ndarray): Spectral envelope.
        aperiodicity      (np.ndarray): Aperiodicity.

    NOTE: CREPE はとても重いらしいので注意。GPUリソースも必要。
    TODO: harvestのf0推定がとても重い。frq ファイルがあれば読むようにする。
          なければ logger で警告を出す。独自に krq ファイルを出力する?

    """
    # F0
    if f0_extractor == 'harvest':
        f0, timeaxis = pyworld.harvest(  # ty: ignore[missing-attribute]  # compiled module lacks stubs
            waveform, sample_rate, frame_period=frame_period, f0_floor=f0_floor, f0_ceil=f0_ceil
        )
    elif f0_extractor == 'dio':
        f0, timeaxis = pyworld.dio(  # ty: ignore[missing-attribute]  # compiled module lacks stubs
            waveform, sample_rate, frame_period=frame_period, f0_floor=f0_floor, f0_ceil=f0_ceil
        )
    elif f0_extractor == 'crepe':
        msg = 'CREPE f0 extractor is not implemented yet.'
        raise NotImplementedError(msg)
    # f0_extractor の指定が harvest, dio, crepe 以外の場合はエラー
    else:
        msg = (
            f'Unknown f0 extractor ({f0_extractor}) is specified. '
            'Select from ["harvest", "dio", "crepe"].'
        )
        raise ValueError(msg)

    # stonemask を適用 (harvest, dio の場合)
    if f0_extractor in ('harvest', 'dio'):
        f0 = pyworld.stonemask(waveform, f0, timeaxis, sample_rate)  # ty: ignore[missing-attribute]  # compiled module lacks stubs

    # spectral_envelope, aperiodicity
    spectral_envelope = pyworld.cheaptrick(waveform, f0, timeaxis, sample_rate)  # ty: ignore[missing-attribute]  # compiled module lacks stubs
    aperiodicity = pyworld.d4c(waveform, f0, timeaxis, sample_rate, threshold=d4c_threshold)  # ty: ignore[missing-attribute]  # compiled module lacks stubs

    return f0, spectral_envelope, aperiodicity


def world_to_waveform(
    f0: np.ndarray,
    spectral_envelope: np.ndarray,
    aperiodicity: np.ndarray,
    sample_rate: int,
    *,
    frame_period: float = DEFAULT_FRAME_PERIOD,
) -> np.ndarray:
    """Convert WORLD features (f0, spectral_envelope, aperiodicity) back to a waveform.

    Args:
        f0                (np.ndarray) : F0 [Hz]
        spectral_envelope (np.ndarray) : Spectral Envelope
        aperiodicity      (np.ndarray) : Aperiodicity
        sample_rate       (int)        : Sample rate [Hz] (元wavのサンプルレート)
        frame_period      (float)      : Frame period [ms]

    Returns:
        wav (np.ndarray): The reconstructed waveform.

    """
    # 特徴量をクリーニング
    f0, spectral_envelope, aperiodicity = _sanitize_world_features(
        f0, spectral_envelope, aperiodicity
    )
    # waveform を合成
    waveform = pyworld.synthesize(f0, spectral_envelope, aperiodicity, sample_rate, frame_period)  # ty: ignore[missing-attribute]  # compiled module lacks stubs
    return waveform


def world_to_npzfile(
    f0: np.ndarray,
    spectral_envelope: np.ndarray,
    aperiodicity: np.ndarray,
    sample_rate: int,
    npz_path: Path | str,
    *,
    compress: bool = False,
) -> None:
    """Save WORLD features to a NPZ file.

    Args:
        f0                (np.ndarray) : F0 [Hz]
        spectral_envelope (np.ndarray) : Spectral envelope
        aperiodicity      (np.ndarray) : Aperiodicity
        npz_path          (Path)       : Output NPZ file path.
        compress          (bool)       : Whether to use compression when saving the NPZ file.
        sample_rate       (int)        : Original sample rate of the audio.

    """
    npz_path = Path(npz_path)
    # 拡張子をチェック
    _validate_npz_path(npz_path)
    # 書き出し
    if not compress:
        np.savez(
            npz_path,
            f0=f0,
            spectral_envelope=spectral_envelope,
            aperiodicity=aperiodicity,
            sample_rate=sample_rate,
        )
    else:
        np.savez_compressed(
            npz_path,
            f0=f0,
            spectral_envelope=spectral_envelope,
            aperiodicity=aperiodicity,
            sample_rate=sample_rate,
        )


def npzfile_to_world(npz_path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Load WORLD features from a NPZ file.

    Args:
        npz_path (Path): Input NPZ file path.

    Returns:
        tuple: The loaded WORLD features (f0, spectral_envelope, aperiodicity).

    """
    npz_path = Path(npz_path)
    # 拡張子をチェック
    if npz_path.suffix != '.npz':
        msg = 'Input path must be .npz file.'
        raise ValueError(msg)
    # 読み取り
    npz = np.load(npz_path)
    return npz['f0'], npz['spectral_envelope'], npz['aperiodicity'], npz['sample_rate']


def world_to_nnsvs(
    f0: np.ndarray,
    sp: np.ndarray,
    ap: np.ndarray,
    sample_rate: int,
    *,
    number_of_mgc_dimensions: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """World 特徴量を nnsvs 対応の形式に変換する。

    Args:
        f0 (np.ndarray)               : F0 [Hz]
        sp (np.ndarray)               : Spectral envelope
        ap (np.ndarray)               : Aperiodicity
        sample_rate (int)             :
            Sample rate of the original audio [Hz]
            (NOTE: もとの音声のサンプリング周波数でありnnsvsのサンプリング周波数でもある)
        number_of_mgc_dimensions (int): Number of mel-generalized cepstral coefficients

    Returns:
        mgc (np.ndarray): mel-generalized cepstral coefficients
        lf0 (np.ndarray): log F0
        vuv (np.ndarray): voiced / unvoiced flag
        bap (np.ndarray): band aperiodicity

    """
    # 特徴量をクリーニング
    f0, sp, ap = _sanitize_world_features(f0, sp, ap)

    # sp -> mgc, f0
    mgc = pyworld.code_spectral_envelope(sp, sample_rate, number_of_mgc_dimensions)  # ty: ignore[missing-attribute]  # compiled module lacks stubs
    # f0 -> lf0
    lf0 = np.zeros_like(f0)
    lf0[np.nonzero(f0)] = np.log(f0[np.nonzero(f0)])
    # vuv を計算
    vuv = (f0 > 0).astype(np.float32)
    # aperiodicity -> bap
    bap = pyworld.code_aperiodicity(ap, sample_rate)  # ty: ignore[missing-attribute]  # compiled module lacks stubs
    # nnsvs 向けの world 特徴量を返す
    return mgc, lf0.reshape(-1, 1), vuv.reshape(-1, 1), bap


def nnsvs_to_world(
    mgc: np.ndarray,
    lf0: np.ndarray,
    vuv: np.ndarray,
    bap: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert NNSVS features to WORLD features.

    Args:
        mgc (np.ndarray) : Mel-generalized cepstral coefficients
        lf0 (np.ndarray) : Log F0
        vuv (np.ndarray) : Voiced / unvoiced flag
        bap (np.ndarray) : Band aperiodicity
        sample_rate (int): Original sample rate of the audio.

    Returns:
        f0                (np.ndarray): F0 [Hz]
        spectral_envelope (np.ndarray): Spectral envelope
        aperiodicity      (np.ndarray): Aperiodicity

    """
    # Automatically determine fft_size from sample_rate
    fft_size = pyworld.get_cheaptrick_fft_size(sample_rate)  # ty: ignore[missing-attribute]  # compiled module lacks stubs
    # mgc -> spectral_envelope
    spectral_envelope = pyworld.decode_spectral_envelope(mgc, sample_rate, fft_size)  # ty: ignore[missing-attribute]  # compiled module lacks stubs
    # lf0 -> f0
    # NOTE: lf0 のみで計算しているがvuvを使うこともできる。
    f0 = np.exp(lf0, where=(lf0 > 0), out=np.zeros_like(lf0))
    # bap -> aperiodicity
    aperiodicity = pyworld.decode_aperiodicity(bap, sample_rate, fft_size)  # ty: ignore[missing-attribute]  # compiled module lacks stubs
    return f0, spectral_envelope, aperiodicity


def nnsvs_to_npzfile(
    mgc: np.ndarray,
    lf0: np.ndarray,
    vuv: np.ndarray,
    bap: np.ndarray,
    sample_rate: int,
    npz_path: Path | str,
) -> None:
    """Save NNSVS features to a NPZ file.

    Args:
        mgc (np.ndarray)  : Mel-generalized cepstral coefficients
        lf0 (np.ndarray)  : Log F0
        vuv (np.ndarray)  : Voiced / unvoiced flag
        bap (np.ndarray)  : Band aperiodicity
        sample_rate (int) : Original sample rate of the audio, before feature extraction.
        npz_path (Path)   : Output NPZ file path.

    """
    npz_path = Path(npz_path)
    # 拡張子をチェック
    _validate_npz_path(npz_path)
    # 書き出し
    np.savez(npz_path, mgc=mgc, lf0=lf0, vuv=vuv, bap=bap, sample_rate=sample_rate)


def npzfile_to_nnsvs(
    npz_path: Path | str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Load NNSVS features from a NPZ file.

    Args:
        npz_path (Path): Input NPZ file path.

    Returns:
        tuple: The loaded NNSVS features (mgc, lf0, vuv, bap).

    """
    npz_path = Path(npz_path)
    # 拡張子をチェック
    if npz_path.suffix != '.npz':
        msg = 'Input path must be .npz file.'
        raise ValueError(msg)
    # 読み取り
    npz = np.load(npz_path)
    return npz['mgc'], npz['lf0'], npz['vuv'], npz['bap'], npz['sample_rate']


def world_to_nnsvs_to_waveform(
    device: torch.device,
    f0: np.ndarray,
    sp: np.ndarray,
    ap: np.ndarray,
    *,
    vocoder_model: torch.nn.Module,
    vocoder_config: DictConfig | ListConfig,
    vocoder_in_scaler: StandardScaler,
    vocoder_frame_period: int = 5,
    use_world_codec: bool = True,
    feature_type: str = 'world',
    vocoder_type: str = 'usfgan',
    vuv_threshold: float = 0.5,
    mgc_dimensions: int = 60,
) -> np.ndarray:
    """通常のWORLD特徴量 (f0, sp, ap) から NNSVS特徴量 (mgc, lf0, vuv, bap) を経由して waveform に変換する。

    Args:
        device (torch.device)          : The device to run the model on.
        f0 (np.ndarray)                : F0 [Hz]
        sp (np.ndarray)                : Spectral envelope
        ap (np.ndarray)                : Aperiodicity
        target_sample_rate (int)       : Target sample rate for the output waveform.
        vocoder_model (torch.nn.Module): The vocoder model.
        vocoder_config (DictConfig)    : The configuration for the vocoder model.
        vocoder_in_scaler (StandardScaler): The input scaler for the vocoder model.
        vocoder_frame_period (int)             : Frame period [ms]
        use_world_codec (bool)         : Whether to use WORLD codec for waveform generation.
        feature_type (str)             : Feature type for the vocoder. Select from ["world", "mel"].
        vocoder_type (str)             : Type of the vocoder. Select from ["world", "pwgan", "usfgan"].
        vuv_threshold (float)          : Threshold for voiced/unvoiced decision.
        mgc_dimensions (int)           : Number of mel-generalized cepstral coefficients.
        resample_type (str)            : Resampling method. Select from `res_type` options of `librosa.resample`. (recommended: soxr_vhq, soxr_hq, kaiser_best)

    Returns:
        waveform (np.ndarray): The generated waveform.

    """
    # vocoder のサンプリング周波数を取得
    vocoder_sample_rate = vocoder_config.data.sample_rate

    # WORLD -> NNSVS 変換
    mgc, lf0, vuv, bap = world_to_nnsvs(
        f0,
        sp,
        ap,
        vocoder_sample_rate,  # ボコーダー入力のサンプリング周波数に沿う
        number_of_mgc_dimensions=mgc_dimensions,
    )
    multistream_features = (mgc, lf0, vuv, bap)

    # NNSVS -> waveform 変換
    waveform = predict_waveform(
        device,
        multistream_features,
        vocoder=vocoder_model,
        vocoder_config=vocoder_config,  # ty: ignore[invalid-argument-type]  # load_vocoder_model の config は DictConfig
        vocoder_in_scaler=vocoder_in_scaler,
        sample_rate=vocoder_sample_rate,
        frame_period=vocoder_frame_period,
        use_world_codec=use_world_codec,
        feature_type=feature_type,
        vocoder_type=vocoder_type,
        vuv_threshold=vuv_threshold,
    )

    # GPUメモリ開放
    if str(device) == 'cuda':
        torch.cuda.empty_cache()

    return waveform  # vocoder_sample_rate
