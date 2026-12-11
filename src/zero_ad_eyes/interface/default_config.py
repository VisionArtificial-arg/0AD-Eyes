"""The default-config generator — the SINGLE source of default values (UI concern).

The typed models in ``application.settings`` carry no defaults; every value the system
would otherwise bury in code lives here, in one explicit ``default_config()``. This is
a UI/interface concern: the ``config`` CLI commands surface it (write / show / validate)
so a user discovers and edits the defaults as data, never by reading source.

Anything that needs "the defaults" — a no-``--config`` run, the base layer under a user's
partial file, the committed ``docs/config.example.json`` — comes from here.
"""

from __future__ import annotations

from pathlib import Path

from zero_ad_eyes.application.settings import (
    AcquisitionSettings,
    BgrColorSetting,
    BlipSettings,
    CalibrationSettings,
    Config,
    ConstructionCueSettings,
    DatasetSettings,
    EventOriginPalette,
    EventSettings,
    FogPalette,
    FogSettings,
    FractionalRegionSetting,
    GarrisonCueSettings,
    GeometrySettings,
    HealthReadSettings,
    HsvWindow,
    HudLayoutRatiosSettings,
    HudPipelineSettings,
    HudSettings,
    MinimapPaletteEntry,
    MinimapSettings,
    OverlaySettings,
    OwnerPalette,
    OwnershipColor,
    OwnershipPalette,
    Paths,
    PerceptionSettings,
    PerfSettings,
    PipelineSettings,
    PreprocessingSettings,
    ResourceCueSetting,
    ScenePipelineSettings,
    SegmentationModelSettings,
    SelectionCueSettings,
    SelectionPanelLayoutSettings,
    StateCueSettings,
    TerritorySettings,
    Thresholds,
    TopBarLayoutSettings,
    TrackingSettings,
    ViewportSettings,
    WorldExtentSettings,
    YoloModelSettings,
)
from zero_ad_eyes.domain.events import EventOrigin
from zero_ad_eyes.domain.minimap import FogState
from zero_ad_eyes.domain.taxonomy import Ownership


def _slot(x: float, width: float) -> FractionalRegionSetting:
    """A full-height HUD text slot at fractional x with fractional width."""

    return FractionalRegionSetting(x=x, y=0.0, width=width, height=1.0)


def _default_thresholds() -> Thresholds:
    return Thresholds(
        min_confidence=0.5,
        min_health=0.0,
        hud_read_max_error=0.01,
        detection_map_target=0.80,
        ownership_accuracy_target=0.98,
        tracking_mota_target=0.70,
        eval_iou_threshold=0.5,
        eval_blip_match_radius=8.0,  # two terrain tiles (4 world units each)
    )


def _default_overlay() -> OverlaySettings:
    return OverlaySettings(
        owner_palette=OwnerPalette(
            colors={
                Ownership.SELF: (60, 180, 75),
                Ownership.ALLY: (0, 130, 200),
                Ownership.ENEMY: (230, 25, 75),
                Ownership.GAIA: (170, 170, 170),
                Ownership.UNKNOWN: (255, 255, 255),
            }
        ),
        fog_palette=FogPalette(
            colors={
                FogState.UNEXPLORED: (20, 20, 20),
                FogState.EXPLORED: (90, 90, 90),
                FogState.VISIBLE: (60, 120, 60),
            }
        ),
        health_good=(60, 180, 75),
        health_warn=(255, 200, 0),
        health_bad=(230, 25, 75),
        health_good_min=0.5,
        health_warn_min=0.25,
        hud_text_color=(255, 255, 255),
        hud_panel_color=(0, 0, 0),
        font_scale=0.4,
        box_thickness=1,
        minimap_fraction=0.25,
        screen_mode="segmentation",
        segmentation_alpha=0.45,
        # the game interface (top bar, minimap, panels) stays clear over the game
        segmentation_ignore_mask="src/zero_ad_eyes/interface/assets/gui_ignore_1080.png",
        motion_compensation=True,
        legend=True,
        event_palette=EventOriginPalette(
            colors={
                EventOrigin.SYSTEM: (255, 80, 80),
                EventOrigin.HUD: (255, 220, 90),
                EventOrigin.MINIMAP: (110, 200, 255),
                EventOrigin.ENTITY: (150, 255, 150),
                EventOrigin.UNKNOWN: (220, 220, 220),
            }
        ),
        event_log_lines=10,
        event_log_hold_frames=90,  # ~6 s at 15 fps
        event_marker_radius=10,
    )


def _default_perception() -> PerceptionSettings:
    return PerceptionSettings(
        ownership_palette=OwnershipPalette(
            colors=(
                OwnershipColor(
                    name="blue",
                    ownership=Ownership.SELF,
                    bands=(HsvWindow(h_lo=100, h_hi=130, s_lo=70, s_hi=255, v_lo=50, v_hi=255),),
                ),
                OwnershipColor(
                    name="green",
                    ownership=Ownership.ALLY,
                    bands=(HsvWindow(h_lo=45, h_hi=85, s_lo=70, s_hi=255, v_lo=50, v_hi=255),),
                ),
                OwnershipColor(
                    name="red",
                    ownership=Ownership.ENEMY,
                    bands=(
                        HsvWindow(h_lo=0, h_hi=10, s_lo=70, s_hi=255, v_lo=50, v_hi=255),
                        HsvWindow(h_lo=170, h_hi=179, s_lo=70, s_hi=255, v_lo=50, v_hi=255),
                    ),
                ),
                OwnershipColor(
                    name="yellow",
                    ownership=Ownership.GAIA,
                    bands=(HsvWindow(h_lo=22, h_hi=34, s_lo=70, s_hi=255, v_lo=50, v_hi=255),),
                ),
            )
        ),
        ownership_min_fraction=0.02,
        ownership_retry_frames=15,  # unowned things (trees, mines) stay unowned
        detect_resources=False,
        resource_cues=(
            ResourceCueSetting(
                entity_type="tree",
                bands=(HsvWindow(h_lo=35, h_hi=85, s_lo=40, s_hi=255, v_lo=30, v_hi=255),),
                min_area=20,
            ),
            ResourceCueSetting(
                entity_type="mine",
                bands=(HsvWindow(h_lo=0, h_hi=179, s_lo=0, s_hi=50, v_lo=50, v_hi=190),),
                min_area=20,
            ),
            ResourceCueSetting(
                entity_type="bush",
                bands=(
                    HsvWindow(h_lo=0, h_hi=8, s_lo=90, s_hi=255, v_lo=60, v_hi=255),
                    HsvWindow(h_lo=168, h_hi=179, s_lo=90, s_hi=255, v_lo=60, v_hi=255),
                ),
                min_area=20,
            ),
            ResourceCueSetting(
                entity_type="fauna",
                bands=(HsvWindow(h_lo=9, h_hi=25, s_lo=60, s_hi=200, v_lo=40, v_hi=190),),
                min_area=20,
            ),
        ),
        health=HealthReadSettings(max_offset=20, s_min=60, v_min=60, min_run=0.15),
        state=StateCueSettings(
            selection=SelectionCueSettings(thickness=3, brightness=200, min_fraction=0.4),
            construction=ConstructionCueSettings(
                edge_density_min=0.12, canny_lo=60.0, canny_hi=180.0
            ),
            garrison=GarrisonCueSettings(
                top_fraction=0.35,
                brightness=200,
                max_saturation=70,
                min_badge_area=6,
                max_badge_width_fraction=0.5,
            ),
        ),
    )


def _default_minimap() -> MinimapSettings:
    return MinimapSettings(
        palette=(
            MinimapPaletteEntry(
                label="self", color=BgrColorSetting(b=235, g=90, r=40), ownership=Ownership.SELF
            ),
            MinimapPaletteEntry(
                label="ally", color=BgrColorSetting(b=60, g=200, r=60), ownership=Ownership.ALLY
            ),
            MinimapPaletteEntry(
                label="enemy", color=BgrColorSetting(b=40, g=40, r=220), ownership=Ownership.ENEMY
            ),
            MinimapPaletteEntry(
                label="gaia", color=BgrColorSetting(b=235, g=235, r=235), ownership=Ownership.GAIA
            ),
        ),
        world_extent=WorldExtentSettings(
            origin_x=0.0, origin_y=0.0, width=1024.0, height=1024.0, flip_y=True
        ),
        fog=FogSettings(rows=16, cols=16, unexplored_max=25.0, visible_min=140.0),
        blips=BlipSettings(tolerance=70.0, min_area=1, max_area=60, confidence=0.8),
        territory=TerritorySettings(tolerance=90.0, min_area=64),
        viewport=ViewportSettings(
            white_min=200, min_area=64, min_side=8, approx_epsilon_fraction=0.02
        ),
        disc_shape=False,
        region_confidence=0.9,
    )


def _default_hud() -> HudSettings:
    return HudSettings(
        top_bar=TopBarLayoutSettings(
            food=_slot(0.03, 0.10),
            wood=_slot(0.15, 0.10),
            stone=_slot(0.27, 0.10),
            metal=_slot(0.39, 0.10),
            population=_slot(0.51, 0.12),
            phase=_slot(0.80, 0.18),
            swatch=FractionalRegionSetting(x=0.0, y=0.2, width=0.025, height=0.6),
            civ=_slot(0.66, 0.13),
        ),
        selection=SelectionPanelLayoutSettings(
            entity_type=FractionalRegionSetting(x=0.05, y=0.05, width=0.9, height=0.25),
            health=FractionalRegionSetting(x=0.05, y=0.35, width=0.5, height=0.25),
            queue=FractionalRegionSetting(x=0.05, y=0.7, width=0.9, height=0.28),
        ),
        ocr_config="--psm 7",
        live_background_interval_s=1.0,  # OCR takes seconds; resources change slowly
    )


def default_config() -> Config:
    """The canonical default configuration — the single source of default values."""

    return Config(
        thresholds=_default_thresholds(),
        paths=Paths(recordings_dir=Path("recordings"), calibration_dir=Path("calibration")),
        overlay=_default_overlay(),
        perception=_default_perception(),
        minimap=_default_minimap(),
        hud=_default_hud(),
        tracking=TrackingSettings(
            iou_threshold=0.3,
            min_hits=3,  # confirmed after 3 sightings; unconfirmed blobs are not remembered
            max_staleness=15,
            decay=0.85,
            combat_drop=0.05,
            depletion_health=0.02,
        ),
        preprocessing=PreprocessingSettings(
            hud=HudPipelineSettings(gaussian_ksize=3, clahe_clip_limit=2.0, clahe_tile=(8, 8)),
            scene=ScenePipelineSettings(
                bilateral_diameter=5,
                bilateral_sigma_color=50.0,
                bilateral_sigma_space=50.0,
                clahe_clip_limit=3.0,
                clahe_tile=(8, 8),
            ),
        ),
        calibration=CalibrationSettings(
            ratios=HudLayoutRatiosSettings(
                top_bar_height=0.035,
                minimap_side=0.20,
                selection_width=0.34,
                selection_height=0.16,
            ),
            theme="default",
            use_anchors=True,
            default_ui_scale=1.0,
            ui_scale_min=0.5,
            ui_scale_max=3.0,
            selfcheck_match_threshold=0.5,
            selfcheck_use_anchors=True,
            persist_profiles=False,
        ),
        perf=PerfSettings(latency_target_ms=66.0, throughput_target_fps=15.0),
        pipeline=PipelineSettings(recalibrate_interval=30, prefetch_inference=True),
        acquisition=AcquisitionSettings(
            offline_fps=30.0,
            offline_video_stride=1,  # e.g. 10 on a 60 fps OBS recording → 6 frames/s
            image_extensions=(".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"),
            live_monitor=1,
            live_fps=30.0,
            record_fourcc="FFV1",  # record_encoder="opencv": lossless FFV1
            record_container=".mkv",  # readable by VideoFileSource
            # Windows branch: ffmpeg encodes on the GPU (NVENC, near-lossless constant QP) so
            # a 1080p30 recording keeps up; FFV1 on the CPU cannot at that rate.
            record_encoder="ffmpeg",
            record_ffmpeg_path="",  # "" = the imageio-ffmpeg binary (ships NVENC)
            record_ffmpeg_args=(
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-tune",
                "hq",
                "-rc",
                "constqp",
                "-qp",
                "16",
                "-pix_fmt",
                "yuv420p",
            ),
            live_decoupled=True,  # capture+record at live_fps; the pipeline takes the newest frame
            capture_backend="wgc",  # Windows Graphics Capture of the game window
            wgc_cursor=False,  # the training frames carry no cursor
            window_title="0 A.D.",  # window/wgc backends: substring of the game window title
            wayland_capture_command=("grim", "-"),  # wlroots/Hyprland; overridable per machine
            portal_source_type="window",  # portal backend: capture a specific window
            portal_cursor="embedded",  # draw the cursor into the captured frame
            portal_helper_python="/usr/bin/python",  # system interpreter w/ PyGObject+GStreamer
            portal_restore_token_file="",  # "" = prompt each session (xdph v3 has no restore)
        ),
        geometry=GeometrySettings(
            camera_error_tolerance=1.0,
            fusion_agreement_scale=1.0,
            fusion_match_radius=20.0,
        ),
        segmentation=SegmentationModelSettings(
            # Matches the U-Net training preprocessing: RGB, resize to 384×288 (W×H),
            # float32/255 (no ImageNet mean/std). Weights ship in-package (best.pt).
            weights_path="src/zero_ad_eyes/infrastructure/model/best.pt",
            input_height=288,
            input_width=384,
            score_threshold=0.0,  # model has no confidence gate; keep all argmax blobs
            min_region_area=16,  # drop pixel-speckle blobs (seg→entity denoise)
            region_max_width=640,  # v3 models predict at 1280x720; regions from 640x360
            # the in-game Argos button (mod/argos) picks one of these by name, live
            model_files={
                "unet_v2": "models/unet_v2.pt",
                "unet_r34": "models/unet_resnet34.pt",
                "segformer_b2": "models/segformer_b2.pt",
            },
            switch_choice_file="%APPDATA%/0ad/config/user.cfg",  # where the game saves it
            switch_default="unet_r34",
        ),
        yolo=YoloModelSettings(
            sidecar_path="models/yolo/sidecar.json",  # copy a training run (MOD-3) here
            conf_threshold=0.15,  # recall-biased (events over silence); filter downstream
            iou_threshold=0.6,
            max_detections=300,  # crowded battles
            imgsz=0,  # use the training size
        ),
        events=EventSettings(
            entity=True,
            hud=True,
            hud_min_resource_delta=1,  # every observable change (events over silence)
            hud_min_selection_health_delta=0.01,
            minimap=True,
            minimap_blip_match_radius=12.0,  # three tiles: a blip moving between frames
            minimap_camera_move_min=4.0,  # one tile
            minimap_territory_min_change=0.002,
            entity_state=True,
            entity_heal_min=0.02,
            entity_move_min_speed=1.0,
            entity_stop_max_speed=0.3,
            entity_spawn_radius=40.0,
            system=True,
            system_low_confidence=0.5,
            system_silent_frames=30,  # ~2 s at 15 fps
        ),
        dataset=DatasetSettings(
            val_fraction=0.15,
            test_fraction=0.15,
            split_seed=0,
            dedup_threshold=2.0,  # near-identical frames (static camera) only
            dedup_thumbnail=32,
            min_instance_pixels=12,  # a few pixels is not a learnable object
            polygon_epsilon=1.0,
            image_variant="rgb",  # GUI on, like real play
        ),
    )
