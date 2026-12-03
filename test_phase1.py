from src.preprocessing import load_image, to_grayscale, image_statistics
import cv2

# 1. Load the image
image = load_image("samples/sample1.jpg")

# 2. Convert to grayscale
gray, seconds = to_grayscale(image)

# 3. Print statistics calculated from the real pixels
print("COLOR IMAGE:", image_statistics(image))
print("GRAYSCALE IMAGE:", image_statistics(gray))
print("Grayscale conversion time: %.5f seconds" % seconds)

# 4. Inspect one pixel (row 10, column 20) in both images
y, x = 10, 20
b, g, r = image[y, x]
print("Pixel at X=%d, Y=%d" % (x, y))
print("  Original: R=%d G=%d B=%d" % (r, g, b))
print("  Grayscale intensity: %d" % gray[y, x])

# 5. Save the grayscale result
cv2.imwrite("samples/sample1_gray.png", gray)
print("Saved samples/sample1_gray.png")