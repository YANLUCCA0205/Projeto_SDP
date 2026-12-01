"""Funções puras dos scripts experimentais de pattern_masks (não exigem ultralytics nem GPU)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from pattern_masks import detect_gaps, generate, occupancy_analysis, shelf_analysis
from pattern_masks.pattern_common import box_area, coverage, intersection_area, iou, vertical_overlap


class GeometryTest(unittest.TestCase):
    def test_areas_and_intersections(self):
        self.assertEqual(box_area([0, 0, 10, 5]), 50)
        self.assertEqual(box_area([10, 0, 0, 5]), 0)
        self.assertEqual(intersection_area([0, 0, 10, 10], [5, 5, 20, 20]), 25)
        self.assertEqual(intersection_area([0, 0, 10, 10], [10, 0, 20, 10]), 0)

    def test_coverage_iou_and_vertical_overlap(self):
        self.assertAlmostEqual(coverage([0, 0, 10, 10], [5, 0, 20, 10]), 0.5)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 15, 10]), 50 / 150)
        self.assertAlmostEqual(vertical_overlap([0, 0, 5, 10], [20, 5, 25, 25]), 0.5)
        self.assertEqual(vertical_overlap([0, 0, 5, 10], [0, 30, 5, 40]), 0)


def item(group_id, x1, x2, y1=0, y2=100, confidence=0.9):
    return {"group_id": group_id, "bbox": [x1, y1, x2, y2], "confidence": confidence}


class DetectGapsTest(unittest.TestCase):
    def test_flags_gap_between_aligned_packages_of_the_same_group(self):
        detections = [item(0, 0, 100), item(0, 200, 300)]  # vão de 100 px = 1.0 largura típica
        [candidate] = detect_gaps.find_candidates(detections)
        self.assertEqual(candidate["bbox"], [100, 0, 200, 100])
        self.assertEqual(candidate["relative_gap"], 1.0)

    def test_ignores_gap_occupied_by_another_object_or_out_of_ratio(self):
        occupied = [item(0, 0, 100), item(0, 200, 300), item(1, 110, 190)]
        self.assertEqual(detect_gaps.find_candidates(occupied), [])
        too_narrow = [item(0, 0, 100), item(0, 120, 220)]  # 0.2 largura típica
        self.assertEqual(detect_gaps.find_candidates(too_narrow), [])

    def test_deduplicate_keeps_largest_gap_first(self):
        small = {"bbox": [100, 0, 190, 100], "relative_gap": 0.9}
        large = {"bbox": [100, 0, 200, 100], "relative_gap": 1.0}
        other = {"bbox": [500, 0, 600, 100], "relative_gap": 0.6}
        self.assertEqual(detect_gaps.deduplicate([small, large, other]), [large, other])


class OccupancyTest(unittest.TestCase):
    SHELVES = [{"id": 1, "y1": 0, "y2": 100}, {"id": 2, "y1": 100, "y2": 200}]

    def test_detection_goes_to_shelf_with_largest_intersection(self):
        low = {"bbox": [0, 120, 50, 190]}
        straddling = {"bbox": [0, 60, 50, 110]}  # 40 px na 1ª, 10 px na 2ª
        outside = {"bbox": [0, 300, 50, 350]}
        first, second = occupancy_analysis.assign_to_shelves([low, straddling, outside], self.SHELVES, 500)
        self.assertEqual(first, [straddling])
        self.assertEqual(second, [low])

    def test_assignment_follows_list_order_even_with_non_contiguous_ids(self):
        # shelf_analysis descarta faixas vazias, então os IDs podem pular (1, 3...).
        shelves = [{"id": 1, "y1": 0, "y2": 100}, {"id": 3, "y1": 200, "y2": 300}]
        det = {"bbox": [0, 210, 50, 290]}
        self.assertEqual(occupancy_analysis.assign_to_shelves([det], shelves, 500), [[], [det]])

    def test_find_gaps_and_mask(self):
        assigned = [{"bbox": [0, 10, 100, 90]}, {"bbox": [200, 10, 300, 90]}]
        self.assertEqual(occupancy_analysis.find_gaps(assigned, 0, 100), [[100, 10, 200, 90]])
        mask = occupancy_analysis.shelf_mask(assigned, 0, 100, 400)
        self.assertEqual(mask.shape, (100, 400))
        self.assertGreater(np.count_nonzero(mask), 0)


class OccupancyHelpersTest(unittest.TestCase):
    def test_measure_shelf_returns_mask_gaps_and_coverage_ratio(self):
        shelf = {"id": 1, "y1": 0, "y2": 100}
        assigned = [{"bbox": [0, 0, 100, 100]}, {"bbox": [200, 0, 300, 100]}]
        mask, gaps, ratio = occupancy_analysis.measure_shelf(shelf, assigned, 400)
        self.assertEqual(mask.shape, (100, 400))
        self.assertAlmostEqual(ratio, 0.5, places=1)  # 2 caixas de 100 px em 400 px de largura (+ borda do retângulo)
        self.assertEqual(gaps, [[100, 0, 200, 100]])

    def test_measure_shelf_without_detections_has_zero_coverage(self):
        _, gaps, ratio = occupancy_analysis.measure_shelf({"id": 2, "y1": 10, "y2": 60}, [], 300)
        self.assertEqual((gaps, ratio), ([], 0.0))

    def test_shelf_report_rounds_coverage_to_percent(self):
        report = occupancy_analysis.shelf_report(3, [{"bbox": [0, 0, 1, 1]}], [[1, 2, 3, 4]], 0.263712)
        self.assertEqual(report, {
            "shelf_id": 3, "detections": 1, "coverage_percent": 26.37, "suspected_gaps": [[1, 2, 3, 4]], "gap_count": 1,
        })

    def test_draw_shelf_paints_only_inside_the_image(self):
        visual = np.zeros((200, 300, 3), dtype=np.uint8)
        occupancy_analysis.draw_shelf(visual, {"id": 1, "y1": 20, "y2": 150}, [{"bbox": [10, 30, 110, 140]}], [], 0.5)
        self.assertGreater(np.count_nonzero(visual), 0)
        self.assertEqual(np.count_nonzero(visual[160:]), 0)  # nada abaixo da prateleira


class OccupancyMainTest(unittest.TestCase):
    """main() de ponta a ponta com a inferência substituída. Os números esperados foram obtidos executando a
    versão anterior à divisão de main(), então este teste garante que a refatoração não alterou o resultado."""

    BOXES = [([10, 30, 110, 140], 0.9), ([250, 30, 350, 140], 0.8), ([480, 30, 580, 140], 0.7),
             ([20, 220, 120, 360], 0.9), ([300, 220, 400, 360], 0.6)]

    def test_main_writes_masks_visual_and_json_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cv2.imwrite(str(tmp / "g.jpg"), np.full((400, 600, 3), 90, dtype=np.uint8))
            shelves = [{"id": 1, "y1": 20, "y2": 150}, {"id": 3, "y1": 200, "y2": 380}]
            (tmp / "shelves.json").write_text(json.dumps({"image_size": [600, 400], "shelves": shelves}))
            with mock.patch.multiple(
                occupancy_analysis, IMAGE=tmp / "g.jpg", SHELVES_JSON=tmp / "shelves.json", OUTPUT=tmp / "out",
                predict_boxes=lambda *args, **kwargs: self.BOXES,
            ), contextlib.redirect_stdout(io.StringIO()) as printed:
                occupancy_analysis.main()
            report = json.loads((tmp / "out" / "occupancy.json").read_text(encoding="utf-8"))
            first, second = report["shelves"]
            self.assertEqual((first["shelf_id"], first["detections"], first["coverage_percent"], first["gap_count"]), (1, 3, 43.12, 2))
            self.assertEqual((second["shelf_id"], second["detections"], second["coverage_percent"], second["gap_count"]), (3, 2, 26.37, 1))
            for name in ("mask_shelf_1.png", "mask_shelf_3.png", "occupancy_visual.png"):
                self.assertTrue((tmp / "out" / name).is_file(), name)
            self.assertIn("Prateleira 3: 2 deteccoes | 26.37% cobertura | 1 vaos candidatos", printed.getvalue())

    def test_main_rejects_shelf_map_with_different_image_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cv2.imwrite(str(tmp / "g.jpg"), np.zeros((40, 60, 3), dtype=np.uint8))
            (tmp / "shelves.json").write_text(json.dumps({"image_size": [999, 999], "shelves": []}))
            with mock.patch.multiple(occupancy_analysis, IMAGE=tmp / "g.jpg", SHELVES_JSON=tmp / "shelves.json"):
                with self.assertRaisesRegex(ValueError, "Dimensoes"):
                    occupancy_analysis.main()


class ShelfAndGenerateTest(unittest.TestCase):
    def test_scale_shelves_to_image_height(self):
        shelves = shelf_analysis.scale_shelves(shelf_analysis.REFERENCE_HEIGHT * 2)
        self.assertEqual([s["id"] for s in shelves], [1, 2, 3, 4, 5, 6])
        self.assertEqual((shelves[0]["y1"], shelves[0]["y2"]), (260, 580))

    def test_groups_similar_colors_and_clamps_boxes(self):
        image = np.zeros((100, 300, 3), dtype=np.uint8)
        image[:, :100] = (0, 0, 255)
        image[:, 100:200] = (0, 0, 250)
        image[:, 200:] = (255, 0, 0)
        boxes = [([-5.0, 0.0, 95.0, 100.0], 0.91234), ([105, 0, 195, 100], 0.8), ([205, 0, 320, 100], 0.7)]
        groups, detections = generate.group_detections(image, boxes)
        self.assertEqual([d["group_id"] for d in detections], [0, 0, 1])
        self.assertEqual(detections[0]["bbox"], [0, 0, 95, 100])
        self.assertEqual(detections[2]["bbox"], [205, 0, 300, 100])
        self.assertEqual(detections[0]["confidence"], 0.9123)
        self.assertEqual(len(groups), 2)


if __name__ == "__main__":
    unittest.main()
