# Elevated zero-maze zone detection

Add an Elevated Zero Maze (EZM) setup to **Edit Analysis Zones**. Define the walkway once, then score open and closed occupancy from existing pose-tracking CSVs. Reuse a saved layout across recordings from the same camera setup and crop.

The elevated zero maze has a ring-shaped walkway with two open and two closed sections. The inner and outer floor edges define the track. The wall ends identify the boundaries between sections. [Original elevated zero-maze design](https://pubmed.ncbi.nlm.nih.gov/7862931/)

## Implementation sequence

1. **Set up the walkway.** Open a tracking CSV with its matching video. Use the existing reference-frame sampling workflow to show the maze, then let the researcher fit and adjust overlays for the inner and outer floor edges. Start with a fixed overhead camera and a fully visible walkway. Show the fitted ring on the video before approval.
2. **Generate the zones.** Let the researcher mark the four open-to-closed boundaries and identify one open section. Generate four curved zones and group them as Open and Closed. Represent each section with the existing polygon zone format, sample adjacent sections from shared boundaries, and give points on a shared boundary deterministic ownership. Keep the center hole and the area beyond the outer edge outside all zones.
3. **Score existing tracks.** Reuse the zone editor's CSV workflow, including the saved zone layout and occupancy summary. Classify finite, detected body centers as Open, Closed, or Outside. Keep undetected or invalid centers as Missing. Write a separate result CSV and preserve the source tracking data. Store the approved ring and sector settings with the layout so they can be reopened and adjusted.
4. **Suggest the ring automatically.** Once manual setup works on lab footage, add **Detect Maze** to suggest the inner and outer edges from the reference frame. Use OpenCV contour and ellipse fitting, then require visual confirmation. If the edges are ambiguous or incomplete, allow manual placement. Keep the wall-end markers editable because the ring fit alone cannot identify the zone boundaries. [OpenCV contour and ellipse fitting](https://docs.opencv.org/4.x/de/d62/tutorial_bounding_rotated_ellipses.html)
5. **Validate before extending.** Compare manual drawing with EZM setup and rescoring on representative lab footage. Use the results to decide whether to add Batch Predict integration. Keep the initial workflow in video pixels. Physical distance and speed need a verified floor-plane calibration.

## Acceptance checks

- The reference overlay follows both floor edges and the four zone boundaries. Reopening the saved layout on the matching video reproduces the overlay and classifications.
- Synthetic tracks cover all four sectors, shared boundaries, the center hole, points outside the ring, and missing tracking. Open, Closed, Outside, and Missing time totals account for all scored frames.
- A cropped recording uses the matching crop coordinates. Reuse across a changed camera view or crop requires a fresh alignment check.
- Applying zones runs without pose inference, preserves the original CSV, and leaves the 91 × 91 cm open-field preset available.
- Hand-scored footage checks agreement around wall ends, under partial occlusion, and after tracking gaps. Measure setup and rescoring time against the existing manual workflow.

## Protocol decision

Use the tracked body center for frame-by-frame occupancy in the first version. Confirm the lab's entry rule before adding entry counts. An all-four-paws protocol would need separate validation.
