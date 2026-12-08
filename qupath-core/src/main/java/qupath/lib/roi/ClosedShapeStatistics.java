/*-
 * #%L
 * This file is part of QuPath.
 * %%
 * Copyright (C) 2014 - 2016 The Queen's University of Belfast, Northern Ireland
 * Contact: IP Management (ipmanagement@qub.ac.uk)
 * Copyright (C) 2018 - 2020 QuPath developers, The University of Edinburgh
 * %%
 * QuPath is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as
 * published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version.
 * 
 * QuPath is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * 
 * You should have received a copy of the GNU General Public License 
 * along with QuPath.  If not, see <https://www.gnu.org/licenses/>.
 * #L%
  * 
 * Modified 2026 by Paul Heisig (QuPath-Rust unofficial fork): native Rust acceleration & performance optimizations.
*/

package qupath.lib.roi;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.awt.Shape;
import java.awt.geom.Area;
import java.awt.geom.Path2D;
import java.awt.geom.PathIterator;
import java.awt.geom.Rectangle2D;
import java.io.Serializable;
import java.util.List;

/**
 * Calculate several shape measurements based on supplied lists of vertices.
 * 
 * @author Pete Bankhead
 *
 */
class ClosedShapeStatistics implements Serializable {

	private static final Logger logger = LoggerFactory.getLogger(ClosedShapeStatistics.class);

	private static final long serialVersionUID = 1L;
	
	private double areaCached = Double.NaN;
	private double perimeterCached = Double.NaN;
	private float centroidXCached = Float.NaN;
	private float centroidYCached = Float.NaN;
	private double minX = Double.NaN, maxX = Double.NaN, minY = Double.NaN, maxY = Double.NaN;
	private int nVertices = 0;
	
	/**
	 * Calculate shape statistics for default pixel width &amp; height of 1.
	 * 
	 * @param vertices
	 */
	public ClosedShapeStatistics(final Vertices vertices) {
		this(vertices, 1, 1);
	}

	/**
	 * Construct precomputed shape statistics directly (used by zero-copy Rust columnar store).
	 */
	ClosedShapeStatistics(double area, double perimeter, float cx, float cy,
			double minX, double maxX, double minY, double maxY, int nVertices) {
		this.areaCached = area;
		this.perimeterCached = perimeter;
		this.centroidXCached = cx;
		this.centroidYCached = cy;
		this.minX = minX;
		this.maxX = maxX;
		this.minY = minY;
		this.maxY = maxY;
		this.nVertices = nVertices;
	}

	/**
	 * Calculate shape statistics for default pixel width &amp; height of 1.
	 * 
	 * Note: This method access a list of multiple vertices relating to a single area, as stored by AreaROI.
	 * It isn't advised to work with this directly, since the manner in which these vertices are stored is important.
	 * 
	 * @param vertices
	 */
	public ClosedShapeStatistics(final List<? extends Vertices> vertices) {
		this(vertices, 1, 1);
	}

	/**
	 * Calculate shape statistics with scaling according to a specified pixel width &amp; height
	 * (affecting the x and y coordinates respectively).
	 * 
	 * @param vertices
	 * @param pixelWidth
	 * @param pixelHeight
	 */
	public ClosedShapeStatistics(final Vertices vertices, final double pixelWidth, final double pixelHeight) {
		if (vertices != null && tryCalculateSimplePolygon(vertices, pixelWidth, pixelHeight))
			return;
		Path2D path = new Path2D.Float();
		if (vertices != null && !vertices.isEmpty()) {
			path.moveTo(vertices.getX(0), vertices.getY(0));
			for (int i = 1; i < vertices.size(); i++) {
				path.lineTo(vertices.getX(i), vertices.getY(i));
			}
			path.closePath();
		}
		calculateShapeMeasurements(path, pixelWidth, pixelHeight);
	}
	
	/**
	 * Calculate shape statistics with scaling according to a specified pixel width &amp; height
	 * (affecting the x and y coordinates respectively).
	 * 
	 * Note: This method access a list of multiple vertices relating to a single area, as stored by AreaROI.
	 * It isn't advised to work with this directly, since the manner in which these vertices are stored is important.
	 * 
	 * @param verticesList
	 * @param pixelWidth
	 * @param pixelHeight
	 */
	public ClosedShapeStatistics(final List<? extends Vertices> verticesList, final double pixelWidth, final double pixelHeight) {
		if (verticesList.isEmpty())
			return;
		if (verticesList.size() == 1) {
			Vertices single = verticesList.get(0);
			if (single != null && tryCalculateSimplePolygon(single, pixelWidth, pixelHeight))
				return;
		}
		Path2D path = new Path2D.Float();
		for (Vertices vertices : verticesList) {
			if (vertices.isEmpty())
				continue;
			path.moveTo(vertices.getX(0), vertices.getY(0));
			for (int i = 1; i < vertices.size(); i++) {
				path.lineTo(vertices.getX(i), vertices.getY(i));				
			}
			path.closePath();			
		}
		calculateShapeMeasurements(path, pixelWidth, pixelHeight);
	}

	private static final int MAX_SIMPLE_POLYGON_FAST_VERTICES = 128;

	/**
	 * Fast exact Shoelace / Green's theorem path for simple non-self-intersecting single-ring polygons
	 * (n in [3, 128]), bypassing {@link Path2D.Float} and {@link Area} construction.
	 * Returns {@code false} for any self-intersecting, >128-vertex, or degenerate ring so the caller
	 * falls back seamlessly to the {@link Area} path.
	 */
	private boolean tryCalculateSimplePolygon(final Vertices vertices, final double pixelWidth, final double pixelHeight) {
		int rawN = vertices.size();
		if (rawN < 3 || rawN > MAX_SIMPLE_POLYGON_FAST_VERTICES)
			return false;
		if (!Double.isFinite(pixelWidth) || !Double.isFinite(pixelHeight) || pixelWidth <= 0 || pixelHeight <= 0)
			return false;

		double[] ux = new double[rawN];
		double[] uy = new double[rawN];
		int n = 0;
		for (int i = 0; i < rawN; i++) {
			double x = vertices.getX(i);
			double y = vertices.getY(i);
			if (!Double.isFinite(x) || !Double.isFinite(y))
				return false;
			if (n == 0 || x != ux[n - 1] || y != uy[n - 1]) {
				ux[n] = x;
				uy[n] = y;
				n++;
			}
		}
		if (n > 1 && ux[n - 1] == ux[0] && uy[n - 1] == uy[0]) {
			n--;
		}
		if (n < 3)
			return false;

		if (!isStrictlyConvexSimple(ux, uy, n) && !isSimplePolygon(ux, uy, n)) {
			return false;
		}

		double localMinX = Double.POSITIVE_INFINITY;
		double localMaxX = Double.NEGATIVE_INFINITY;
		double localMinY = Double.POSITIVE_INFINITY;
		double localMaxY = Double.NEGATIVE_INFINITY;
		double refX = ux[0] * pixelWidth;
		double refY = uy[0] * pixelHeight;
		double perimeter = 0.0;
		double areaSigned = 0.0;
		double cx = 0.0;
		double cy = 0.0;

		double x0 = refX;
		double y0 = refY;
		for (int i = 0; i < n; i++) {
			if (x0 < localMinX) localMinX = x0;
			if (x0 > localMaxX) localMaxX = x0;
			if (y0 < localMinY) localMinY = y0;
			if (y0 > localMaxY) localMaxY = y0;

			int next = (i + 1 == n) ? 0 : i + 1;
			double x1 = ux[next] * pixelWidth;
			double y1 = uy[next] * pixelHeight;

			double segDx = x1 - x0;
			double segDy = y1 - y0;
			perimeter += Math.sqrt(segDx * segDx + segDy * segDy);

			double dx0 = x0 - refX;
			double dy0 = y0 - refY;
			double dx1 = x1 - refX;
			double dy1 = y1 - refY;
			double cross = dx0 * dy1 - dx1 * dy0;
			cx += (dx0 + dx1) * cross;
			cy += (dy0 + dy1) * cross;
			areaSigned += 0.5 * cross;

			x0 = x1;
			y0 = y1;
		}

		double area = Math.abs(areaSigned);
		if (!(area > 0.0) || !Double.isFinite(area) || !Double.isFinite(perimeter))
			return false;
		double invSixArea = 1.0 / (6.0 * areaSigned);
		double centroidX = refX + cx * invSixArea;
		double centroidY = refY + cy * invSixArea;
		if (!Double.isFinite(centroidX) || !Double.isFinite(centroidY))
			return false;
		float cxf = (float) centroidX;
		float cyf = (float) centroidY;
		if (cxf < localMinX || cxf > localMaxX || cyf < localMinY || cyf > localMaxY)
			return false;

		this.minX = localMinX;
		this.maxX = localMaxX;
		this.minY = localMinY;
		this.maxY = localMaxY;
		this.areaCached = area;
		this.perimeterCached = perimeter;
		this.centroidXCached = cxf;
		this.centroidYCached = cyf;
		this.nVertices = n;
		return true;
	}

	/**
	 * O(n) fast-accept check for strictly convex, single-winding (non-star) polygons.
	 * A closed polygon with all consecutive turns strictly of the same sign has winding number 1
	 * if and only if its edge half-plane direction flips exactly twice around the ring.
	 */
	private static boolean isStrictlyConvexSimple(final double[] x, final double[] y, final int n) {
		int turnSign = 0;
		boolean firstUp = false;
		boolean prevUp = false;
		int upTransitions = 0;

		for (int i = 0; i < n; i++) {
			int i1 = (i + 1 == n) ? 0 : i + 1;
			int i2 = (i1 + 1 == n) ? 0 : i1 + 1;

			double dx1 = x[i1] - x[i];
			double dy1 = y[i1] - y[i];
			double dx2 = x[i2] - x[i1];
			double dy2 = y[i2] - y[i1];

			double cross = dx1 * dy2 - dy1 * dx2;
			if (cross == 0.0)
				return false;
			int s = cross > 0.0 ? 1 : -1;
			if (turnSign == 0) {
				turnSign = s;
			} else if (s != turnSign) {
				return false;
			}

			boolean up = (dy1 > 0.0) || (dy1 == 0.0 && dx1 > 0.0);
			if (i == 0) {
				firstUp = up;
			} else if (up != prevUp) {
				upTransitions++;
				if (upTransitions > 2)
					return false;
			}
			prevUp = up;
		}
		if (prevUp != firstUp) {
			upTransitions++;
		}
		return upTransitions == 2;
	}

	/**
	 * General simple-polygon check (bounding-box rejected pairwise non-adjacent edge intersection test)
	 * for small concave polygons (n <= 128).
	 */
	private static boolean isSimplePolygon(final double[] x, final double[] y, final int n) {
		// Reject 180-degree spikes / fold-backs between adjacent edges
		for (int i = 0; i < n; i++) {
			int prev = (i == 0) ? n - 1 : i - 1;
			int next = (i + 1 == n) ? 0 : i + 1;
			double dx1 = x[i] - x[prev];
			double dy1 = y[i] - y[prev];
			double dx2 = x[next] - x[i];
			double dy2 = y[next] - y[i];
			double cross = dx1 * dy2 - dy1 * dx2;
			if (cross == 0.0 && (dx1 * dx2 + dy1 * dy2) <= 0.0)
				return false;
		}

		double[] eMinX = new double[n];
		double[] eMaxX = new double[n];
		double[] eMinY = new double[n];
		double[] eMaxY = new double[n];
		for (int i = 0; i < n; i++) {
			int i1 = (i + 1 == n) ? 0 : i + 1;
			double ax = x[i], bx = x[i1];
			double ay = y[i], by = y[i1];
			if (ax <= bx) {
				eMinX[i] = ax;
				eMaxX[i] = bx;
			} else {
				eMinX[i] = bx;
				eMaxX[i] = ax;
			}
			if (ay <= by) {
				eMinY[i] = ay;
				eMaxY[i] = by;
			} else {
				eMinY[i] = by;
				eMaxY[i] = ay;
			}
		}

		for (int i = 0; i < n - 2; i++) {
			int i1 = i + 1;
			double ax = x[i], ay = y[i];
			double bx = x[i1], by = y[i1];
			double minXi = eMinX[i], maxXi = eMaxX[i];
			double minYi = eMinY[i], maxYi = eMaxY[i];
			int jLimit = (i == 0) ? n - 1 : n;
			for (int j = i + 2; j < jLimit; j++) {
				if (maxXi < eMinX[j] || eMaxX[j] < minXi || maxYi < eMinY[j] || eMaxY[j] < minYi)
					continue;
				int j1 = (j + 1 == n) ? 0 : j + 1;
				if (segmentsIntersectOrTouch(ax, ay, bx, by, x[j], y[j], x[j1], y[j1]))
					return false;
			}
		}
		return true;
	}

	private static boolean segmentsIntersectOrTouch(
			double ax, double ay, double bx, double by,
			double cx, double cy, double dx, double dy) {
		double abx = bx - ax, aby = by - ay;
		double o1 = abx * (cy - ay) - aby * (cx - ax);
		double o2 = abx * (dy - ay) - aby * (dx - ax);
		if ((o1 > 0.0 && o2 > 0.0) || (o1 < 0.0 && o2 < 0.0))
			return false;
		double cdx = dx - cx, cdy = dy - cy;
		double o3 = cdx * (ay - cy) - cdy * (ax - cx);
		double o4 = cdx * (by - cy) - cdy * (bx - cx);
		if ((o3 > 0.0 && o4 > 0.0) || (o3 < 0.0 && o4 < 0.0))
			return false;
		// Bounding boxes already overlap; non-strict opposite orientations imply crossing, touch, or collinear overlap
		return true;
	}
	
	
	@Deprecated
	ClosedShapeStatistics(final Shape shape) {
		this(shape, 1, 1);
	}
	
	@Deprecated
	ClosedShapeStatistics(final Shape shape, final double pixelWidth, final double pixelHeight) {
		calculateShapeMeasurements(shape, pixelWidth, pixelHeight);
	}

	private static PathIterator getPathIterator(final Shape shape, double flatness) {
		if (shape instanceof Area area)
			return area.getPathIterator(null, flatness);
		else {
			// Try to get path iterator from an area - but if this is empty, it suggests we just have a line,
			// in which case we should use the default iterator (whatever that is)
			Area area = new Area(shape);
			if (area.isEmpty())
				return shape.getPathIterator(null, flatness);
			else {
				return area.getPathIterator(null, flatness);
			}
		}
	}
	
	private void calculateShapeMeasurements(final Shape shape, final double pixelWidth, final double pixelHeight) {
		double perimeter = 0;		
		double cx = 0;
		double cy = 0;
		double areaTempSigned = 0;
		double areaCached = 0;
		
		double flatness = 0.01;
		
		// Get a path iterator, with flattening involved
		PathIterator iter = getPathIterator(shape, flatness);
		double[] seg = new double[6];
		double startX = Double.NaN, startY = Double.NaN;
		minX = Double.POSITIVE_INFINITY;
		maxX = Double.NEGATIVE_INFINITY;
		minY = Double.POSITIVE_INFINITY;
		maxY = Double.NEGATIVE_INFINITY;
		double sumCenterX = 0, sumCenterY = 0;
		double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
		int nPaths = 0;
		while (!iter.isDone()) {
			switch(iter.currentSegment(seg)) {
			case PathIterator.SEG_MOVETO:
				// Log starting positions - need them again for closing the path
				startX = seg[0] * pixelWidth;
				startY = seg[1] * pixelHeight;
				x0 = startX;
				y0 = startY;
				updateMinMax(x0, y0);
				iter.next();
				nPaths++; // Starting another sub-path
				areaCached += areaTempSigned;
				areaTempSigned = 0;
				nVertices++;
				continue;
			case PathIterator.SEG_CLOSE:
				x1 = startX;
				y1 = startY;
				break;
			case PathIterator.SEG_LINETO:
				x1 = seg[0] * pixelWidth;
				y1 = seg[1] * pixelHeight;
				updateMinMax(x1, y1);
				nVertices++;
				break;
			default:
				// Shouldn't happen because of flattened PathIterator
				throw new RuntimeException("Invalid polygon in " + this + " - only line connections are allowed");
			};
			// Update the calculations
			double segLength = Math.sqrt((x1 - x0)*(x1 - x0) + (y1 - y0)*(y1 - y0));
			perimeter += segLength;
//			area += ((x1 - x0) * (y1 + y0)*0.5);
			// For centroid calculations, see http://en.wikipedia.org/wiki/Centroid#Centroid_of_polygon			
			cx += (x0 + x1) * (x0 * y1 - x1 * y0);
			cy += (y0 + y1) * (x0 * y1 - x1 * y0);
			areaTempSigned += 0.5 * (x0 * y1 - x1 * y0);
			// We need a difference centroid calculation if the area is zero - so treat as a line
			sumCenterX += (x0 + x1) / 2 * segLength;
			sumCenterY += (y0 + y1) / 2 * segLength;
			// Update the coordinates
			x0 = x1;
			y0 = y1;
			iter.next();
		}
//		Line2D.Double line = new Line2D.Double();
//		Line2D.linesIntersect(x1, y1, x2, y2, x3, y3, x4, y4)
//		logger.info("POLYGON - Area: " + area + ", Signed area: " + areaSigned);
		this.areaCached = Math.abs(areaCached + areaTempSigned);
		if (nPaths == 1) {
			// The perimeter only makes sense if we have a single path
			perimeterCached = perimeter;
		} else {
			perimeterCached = Double.NaN;
		}
		if (this.areaCached > 0) {
			// Calculate centroid within area
			centroidXCached = (float)(cx / (6 * (areaCached + areaTempSigned)));
			centroidYCached = (float)(cy / (6 * (areaCached + areaTempSigned)));
		} else {
			// Calculate centroid from boundary
			centroidXCached = (float)(sumCenterX / perimeter);
			centroidYCached = (float)(sumCenterY / perimeter);
		}

		// I'm not entirely sure I have correctly deciphered Java's shapes... so do some basic sanity checking
		Rectangle2D bounds = shape.getBounds2D();
		if (pixelWidth != 1 || pixelHeight != 1) {
			bounds.setFrame(
					bounds.getX() * pixelWidth,
					bounds.getY() * pixelHeight,
					bounds.getWidth() * pixelWidth,
					bounds.getHeight() * pixelHeight);
		}
		assert this.areaCached <= bounds.getWidth() * bounds.getHeight();
		if (bounds.getWidth() > 0 && bounds.getHeight() > 0) {
			assert bounds.contains(centroidXCached, centroidYCached);
		} else {
			logger.debug("Shape measurements requested for shape with zero-area bounding box");
		}
	}
	
	
	public final double getBoundsX() {
		return minX;
	}

	public final double getBoundsY() {
		return minY;
	}

	public final double getBoundsWidth() {
		return maxX - minX;
	}

	public final double getBoundsHeight() {
		return maxY - minY;
	}
	
	private final void updateMinMax(final double x, final double y) {
		if (x < minX)
			minX = x;
		if (x > maxX)
			maxX = x;
		if (y < minY)
			minY = y;
		if (y > maxY)
			maxY = y;
	}
	
	
	public final double getCentroidX() {
		return centroidXCached;
	}

	public final double getCentroidY() {
		return centroidYCached;
	}

	public final double getArea() {
		return areaCached;
	}

	public final double getPerimeter() {
		return perimeterCached;
	}
	
//	public void translateCentroid(final double dx, final double dy) {
//		centroidXCached += dx;
//		centroidYCached += dy;
//		minX += dx;
//		minY += dy;
//		maxX += dx;
//		maxY += dy;
//	}
	
	public final int getNVertices() {
		return nVertices;
	}
	
}
