import cv2
import numpy as np
import pytest

from floorball_ai.jersey_ocr import ocr_available, read_numbers


@pytest.mark.skipif(not ocr_available(), reason="EasyOCR není nainstalován")
def test_reads_jersey_number():
    img = np.zeros((220, 110, 3), np.uint8)
    img[:] = (40, 40, 200)  # červený dres
    cv2.putText(img, "17", (12, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 6)
    nums = [n for n, _ in read_numbers(img)]
    assert 17 in nums
