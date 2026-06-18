# R script to read the tumor feature annotation matrix from CSV and display it

# 1. Define relative file paths
csv_path <- "data/class_matrix.csv"
output_png <- "results/reconstructed_map.png"

# Verify input exists
if (!file.exists(csv_path)) {
  stop(sprintf("Input CSV not found at: %s. Please ensure you run this script from the repository root.", csv_path))
}

# 2. Read the CSV file (no headers)
class_matrix <- as.matrix(read.csv(csv_path, header = FALSE))
h <- nrow(class_matrix)
w <- ncol(class_matrix)
cat(sprintf("Loaded matrix of size: %d x %d\n", h, w))

# 3. Define color scheme matching the website legend
# 0 -> White (Background)
# 1 -> Purple (Infiltrating Tumor)
# 2 -> Green (Cellular Tumor)
# 3 -> Red (IThbv - Hyperplastic blood vessels in IT)
# 4 -> Orange (CThbv - Hyperplastic blood vessels in CT)
colors <- c(
  "#FFFFFF", # 0
  "#BF2AC8", # 1
  "#5FCB3D", # 2
  "#FF0000", # 3
  "#EC712E"  # 4
)

# 4. Map the matrix values to colors
color_matrix <- matrix(colors[class_matrix + 1], nrow = h, ncol = w)

# 5. Create a PNG output in the results folder
# Ensure the results directory exists
if (!dir.exists("results")) {
  dir.create("results")
}

png(output_png, width = w + 550, height = h, res = 100)
par(mar = c(1, 1, 1, 1), xpd = TRUE)

# Create an empty plot with the correct dimensions
plot(1, type = "n", xlim = c(0, w + 550), ylim = c(0, h), 
     axes = FALSE, xlab = "", ylab = "", asp = 1)

# Draw the raster image
raster_img <- as.raster(color_matrix)
rasterImage(raster_img, 0, 0, w, h)

# Add a box around the image
rect(0, 0, w, h, border = "darkgray", lwd = 2)

# 6. Add legend on the right side
legend_labels <- c(
  "Background / Unannotated",
  "Infiltrating Tumor (IT)",
  "Cellular Tumor (CT)",
  "Hyperplastic blood vessels in IT (IThbv)",
  "Hyperplastic blood vessels in CT (CThbv)"
)

legend(
  x = w + 20, y = h * 0.85,
  legend = legend_labels,
  fill = colors,
  border = "black",
  bty = "n",
  cex = 1.1,
  title = "Tumor Feature Annotation",
  title.font = 2,
  y.intersp = 1.5
)

invisible(dev.off())
cat(sprintf("Successfully saved display to: %s\n", output_png))
