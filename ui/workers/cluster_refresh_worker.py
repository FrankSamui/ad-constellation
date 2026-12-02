"""Background worker for recomputing cluster overlays and similarity annotations."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

from PyQt5.QtCore import QThread, pyqtSignal

from core.i18n import DEFAULT_LANGUAGE, tr

from services.cluster_similarity_service import ClusterSimilarityService
from visualization.overlay_constellation import ConstellationOverlayController


class ClusterRefreshCanceledError(RuntimeError):
    """Raised when the user cancels cluster preparation during inference."""



class ClusterRefreshWorker(QThread):
    """Compute the active cluster combo and cluster similarity annotations off the UI thread."""

    progress_changed = pyqtSignal(int, str)
    finished_success = pyqtSignal(str, object)
    failed = pyqtSignal(str)
    canceled = pyqtSignal(str)

    def __init__(
        self,
        main_window: 'MainWindow',
        *,
        cluster_similarity_root: str,
        model_key: str,
        combo_key: str,
        subject: str,
        explain_graph_payload: Dict[str, Any],
        roi_label_map: Dict[str, Any],
        gat_nodes: Iterable[Dict[str, Any]],
        granularity_value: int,
        distance_limit: float,
        similarity_min_cluster_nodes: int,
        classification_target: str,
    ) -> None:
        super().__init__(main_window)
        self.cluster_similarity_root = str(cluster_similarity_root)
        self.model_key = str(model_key)
        self.combo_key = str(combo_key)
        self.subject = str(subject)
        self.explain_graph_payload = dict(explain_graph_payload)
        self.roi_label_map = dict(roi_label_map)
        self.gat_nodes = [dict(item) for item in gat_nodes if isinstance(item, dict)]
        self.granularity_value = int(granularity_value)
        self.distance_limit = float(distance_limit)
        self.similarity_min_cluster_nodes = int(similarity_min_cluster_nodes)
        self.classification_target = str(classification_target)
        self.language = getattr(main_window, 'language', DEFAULT_LANGUAGE)
        self._cancel_requested = False

    def request_cancel(self) -> None:
        """Request cooperative cancellation at the next safe checkpoint."""
        self._cancel_requested = True

    def _check_cancel(self) -> None:
        if self._cancel_requested:
            raise ClusterRefreshCanceledError(self._t('inference_canceled_message'))

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)

    def run(self) -> None:
        try:
            self._check_cancel()
            self.progress_changed.emit(5, self._t('cluster_worker_preparing'))
            overlay = ConstellationOverlayController()
            overlay.configure(self.explain_graph_payload, self.roi_label_map)
            overlay.update_nodes(self.gat_nodes)
            self._check_cancel()
            overlay.set_granularity(self.granularity_value)
            overlay.set_distance_limit(self.distance_limit)
            overlay.set_min_cluster_nodes(1)

            self.progress_changed.emit(35, self._t('cluster_worker_building'))
            base_records = overlay.build_cluster_records(subject=self.subject)
            self._check_cancel()

            service = ClusterSimilarityService(self.cluster_similarity_root)
            self.progress_changed.emit(55, self._t('cluster_worker_checking_bundle'))
            self._check_cancel()
            if not service.has_bundle(self.model_key, self.combo_key):
                message = self._t('cluster_macro_unavailable_inline', model_key=self.model_key, combo_key=self.combo_key)
                annotated_records = [
                    {**dict(record), 'similarity_analysis': 'unavailable', 'similarity_message': message}
                    for record in base_records
                ]
                self.progress_changed.emit(100, self._t('cluster_worker_prepared'))
                self.finished_success.emit(self.combo_key, annotated_records)
                return

            eligible_records = [
                dict(record)
                for record in base_records
                if int(record.get('node_count', 0)) >= self.similarity_min_cluster_nodes
            ]
            if not eligible_records:
                self.progress_changed.emit(100, self._t('cluster_worker_prepared'))
                self.finished_success.emit(self.combo_key, [dict(record) for record in base_records])
                return

            self.progress_changed.emit(75, self._t('cluster_worker_running_inference'))
            self._check_cancel()
            annotated_eligible = service.annotate_clusters(
                self.model_key,
                self.combo_key,
                eligible_records,
                classification_target=self.classification_target,
            )
            self._check_cancel()
            annotated_by_index = {int(record.get('cluster_index', -1)): dict(record) for record in annotated_eligible}
            annotated_records = [
                dict(annotated_by_index.get(int(record.get('cluster_index', -1)), record))
                for record in base_records
            ]
            self.progress_changed.emit(100, self._t('cluster_worker_prepared'))
            self.finished_success.emit(self.combo_key, annotated_records)
        except ClusterRefreshCanceledError as exc:
            self.canceled.emit(str(exc))
        except Exception as exc:
            self.failed.emit(str(exc))
