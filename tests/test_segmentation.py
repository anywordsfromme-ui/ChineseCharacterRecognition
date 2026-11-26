import unittest
import numpy as np
from PIL import Image, ImageDraw

try:
    from studio.segmentation import segment_image
except ImportError:
    segment_image = None


@unittest.skipIf(segment_image is None, "OpenCV is required")
class SegmentationTests(unittest.TestCase):
    def render(self, glyphs, positions, size=(240, 100)):
        image=Image.new("RGB",size,"white")
        draw=ImageDraw.Draw(image)
        for glyph,(x,y) in zip(glyphs,positions):
            if glyph=="dots":
                draw.rectangle((x,y,x+8,y+8),fill="black")
                draw.rectangle((x+15,y+15,x+25,y+25),fill="black")
            else:
                draw.rectangle((x,y,x+20,y+25),fill="black")
        return image

    def test_single_character_region(self):
        _, regions, _=segment_image(self.render(["x"],[(20,20)]))
        self.assertEqual(len(regions),1)

    def test_horizontal_characters(self):
        _, regions, order=segment_image(self.render(["x","x","x"],[(10,20),(70,20),(130,20)]))
        self.assertEqual(len(regions),3)
        self.assertEqual(order,"horizontal")
        self.assertLess(regions[0][0],regions[-1][0])

    def test_multiple_lines(self):
        image=self.render(["x"]*4,[(10,10),(70,10),(10,60),(70,60)])
        _, regions, order=segment_image(image)
        self.assertEqual(len(regions),4)
        self.assertEqual(order,"horizontal")
        self.assertLess(regions[0][1],regions[-1][1])

    def test_vertical_reading_order(self):
        image=self.render(["x"]*3,[(70,5),(70,40),(70,75)])
        _, regions, order=segment_image(image)
        self.assertEqual(len(regions),3)
        self.assertEqual(order,"vertical")
        self.assertLess(regions[0][1],regions[-1][1])

    def test_close_distinct_symbols_remain_separate(self):
        _, regions, _=segment_image(self.render(["x","x"],[(20,20),(46,20)]))
        self.assertEqual(len(regions),2)

    def test_small_noise_is_removed(self):
        image=self.render(["x"],[(20,20)])
        ImageDraw.Draw(image).point((200,80),fill="black")
        _, regions, _=segment_image(image)
        self.assertEqual(len(regions),1)

    def test_disconnected_strokes_join(self):
        _, regions, _=segment_image(self.render(["dots"],[(20,20)]))
        self.assertEqual(len(regions),1)

    def test_empty_image(self):
        _, regions, _=segment_image(Image.new("RGB",(100,80),"white"))
        self.assertEqual(regions,[])

    def test_invalid_input(self):
        with self.assertRaises(ValueError): segment_image(None)

if __name__=="__main__": unittest.main()
