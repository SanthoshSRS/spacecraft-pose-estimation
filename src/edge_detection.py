"""
Edge detection module using Canny algorithm.
"""
import numpy as np
import cv2
from typing import Tuple, Optional


class EdgeDetector:
    """Canny edge detector with configurable parameters."""
    
    def __init__(self, 
                 gaussian_kernel: int = 5,
                 gaussian_sigma: float = 1.0,
                 canny_low: int = 50,
                 canny_high: int = 150,
                 morph_kernel_size: int = 3):
        """
        Initialize edge detector.
        
        Args:
            gaussian_kernel: Kernel size for Gaussian blur (odd number)
            gaussian_sigma: Standard deviation for Gaussian blur
            canny_low: Lower threshold for Canny hysteresis
            canny_high: Upper threshold for Canny hysteresis
            morph_kernel_size: Kernel size for morphological operations
        """
        self.gaussian_kernel = gaussian_kernel
        self.gaussian_sigma = gaussian_sigma
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.morph_kernel_size = morph_kernel_size
    
    def detect_edges(self, image: np.ndarray, return_gradients: bool = False) -> np.ndarray:
        """
        Detect edges in image using Canny algorithm.
        
        Args:
            image: Input image (grayscale or BGR)
            return_gradients: If True, also return gradient magnitude and direction
            
        Returns:
            Binary edge map (uint8, 0 or 255)
            If return_gradients=True: (edges, gradient_magnitude, gradient_direction)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, 
                                    (self.gaussian_kernel, self.gaussian_kernel), 
                                    self.gaussian_sigma)
        
        # Compute gradients if requested
        if return_gradients:
            sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
            gradient_direction = np.arctan2(sobely, sobelx)
        
        # Apply Canny edge detection
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)
        
        # Optional: morphological closing to connect nearby edges
        kernel = np.ones((self.morph_kernel_size, self.morph_kernel_size), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        if return_gradients:
            return edges, gradient_magnitude, gradient_direction
        else:
            return edges
    
    def extract_edge_points(self, edges: np.ndarray) -> np.ndarray:
        """
        Extract (x, y) coordinates of edge pixels.
        
        Args:
            edges: Binary edge map
            
        Returns:
            Nx2 array of (x, y) edge coordinates
        """
        edge_points = np.argwhere(edges > 0)
        # Convert from (row, col) to (x, y)
        edge_points = edge_points[:, [1, 0]]
        return edge_points
    
    def compute_edge_orientation_histogram(self, 
                                          edges: np.ndarray, 
                                          gradient_direction: np.ndarray,
                                          n_bins: int = 36) -> np.ndarray:
        """
        Compute orientation histogram of edge gradients (for fast template matching).
        
        Args:
            edges: Binary edge map
            gradient_direction: Gradient direction at each pixel
            n_bins: Number of orientation bins (default 36 = 10° bins)
            
        Returns:
            Normalized histogram of length n_bins
        """
        # Extract gradient directions at edge locations
        edge_mask = edges > 0
        edge_orientations = gradient_direction[edge_mask]
        
        # Bin orientations (convert from [-pi, pi] to [0, 2*pi])
        edge_orientations = (edge_orientations + np.pi) % (2 * np.pi)
        
        # Compute histogram
        hist, _ = np.histogram(edge_orientations, bins=n_bins, range=(0, 2*np.pi))
        
        # Normalize
        hist = hist.astype(np.float32)
        if hist.sum() > 0:
            hist /= hist.sum()
        
        return hist


def compute_chamfer_distance(edges1: np.ndarray, edges2: np.ndarray, 
                             max_distance: Optional[float] = None) -> float:
    """
    Compute asymmetric Chamfer distance from edges1 to edges2.
    
    The Chamfer distance measures how close each point in edges1 is to the nearest
    point in edges2. Lower values indicate better alignment.
    
    Args:
        edges1: Binary edge map (query)
        edges2: Binary edge map (template)
        max_distance: Maximum distance to consider (for speed)
        
    Returns:
        Average Chamfer distance
    """
    # Compute distance transform of edges2
    # Distance transform gives distance to nearest non-zero pixel
    dist_transform = cv2.distanceTransform((255 - edges2).astype(np.uint8), 
                                          cv2.DIST_L2, 5)
    
    # Extract edge points from edges1
    edge_coords = np.argwhere(edges1 > 0)
    
    if len(edge_coords) == 0:
        return float('inf')
    
    # Get distances for each edge point in edges1
    distances = dist_transform[edge_coords[:, 0], edge_coords[:, 1]]
    
    # Apply max distance threshold if specified
    if max_distance is not None:
        distances = np.minimum(distances, max_distance)
    
    # Return average distance
    return distances.mean()


def compute_bidirectional_chamfer_distance(edges1: np.ndarray, 
                                          edges2: np.ndarray) -> float:
    """
    Compute symmetric (bidirectional) Chamfer distance.
    
    Args:
        edges1: Binary edge map
        edges2: Binary edge map
        
    Returns:
        Average of forward and backward Chamfer distances
    """
    d1 = compute_chamfer_distance(edges1, edges2)
    d2 = compute_chamfer_distance(edges2, edges1)
    return (d1 + d2) / 2
