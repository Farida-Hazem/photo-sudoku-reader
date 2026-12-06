Photo Sudoku Reader - dataset (CSCE 4603 Fundamentals of Computer Vision, Fall 2026)

60 phone photos of 20 printed Sudoku puzzles, 3 photos per puzzle, all taken by our team.
  P01-P15 = training puzzles (45 photos)
  P16-P20 = test puzzles (15 photos), never used for training

Files
  Pxx_a.jpg   straight, well-lit photo of puzzle Pxx
  Pxx_b.jpg   tilted about 20-30 degrees
  Pxx_c.jpg   uneven light or a hand shadow across the grid
  ground_truth.csv   for each puzzle: the 81 given digits row by row (0 = empty cell)
                     and the full 81-digit solution
  photo_index.csv    photo name -> original camera file, puzzle, shot, split

Capture: iPhone 16 (P01-P10) and iPhone 11 (P11-P20), 25 Nov 2026; puzzles printed on A4 paper,
photographed on a wooden table. The puzzles were generated with unique solutions in 9 fonts,
5 grid sizes and 3 shaded designs.
Processing: converted from HEIC to JPG, rotated upright, cropped to the page with a small margin
(no perspective correction), longest side resized to 2400 px.

The synthetic training digits are not stored here; the notebook renders them with cv2.putText.
