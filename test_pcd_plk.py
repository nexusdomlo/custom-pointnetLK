import open3d as o3d
import argparse
import os
import sys
import numpy as np
import torch
import torchvision
from model import PointLK, PointNet_features
import data

def visualize_result(template, source, est_T):
    """Visualizes the registration result."""
    template, source, est_T = template[0], source[0], est_T[0]
    transformed_source = np.matmul(est_T[0:3, 0:3], source.T).T + est_T[0:3, 3]

    template_ = o3d.geometry.PointCloud()
    source_ = o3d.geometry.PointCloud()
    transformed_source_ = o3d.geometry.PointCloud()

    template_.points = o3d.utility.Vector3dVector(template)
    source_.points = o3d.utility.Vector3dVector(source)
    transformed_source_.points = o3d.utility.Vector3dVector(transformed_source)

    template_.paint_uniform_color([1, 0, 0])  # Red for template
    source_.paint_uniform_color([0, 1, 0])    # Green for source
    transformed_source_.paint_uniform_color([0, 0, 1])  # Blue for transformed source

    o3d.visualization.draw_geometries([template_, source_, transformed_source_])

def resample_point_cloud(points, n_points):
    """Resamples the point cloud to have a fixed number of points."""
    num_original_points = points.shape[0]
    if num_original_points == n_points:
        return points
    
    if num_original_points > n_points:
        # If more points than needed, randomly sample without replacement
        indices = np.random.choice(num_original_points, n_points, replace=False)
    else:
        # If fewer points, sample with replacement
        indices = np.random.choice(num_original_points, n_points, replace=True)
        
    return points[indices, :]

def read_data_from_pcd(args):
    """Reads template and source point clouds from .pcd files."""
    # Load PCD files
    try:
        template_pcd = o3d.io.read_point_cloud(args.template_path)
        source_pcd = o3d.io.read_point_cloud(args.source_path)
    except Exception as e:
        print(f"Error loading PCD files: {e}")
        sys.exit(1)

    if not template_pcd.has_points() or not source_pcd.has_points():
        print("One or both PCD files are empty or could not be read.")
        sys.exit(1)

    # Convert to numpy arrays
    template_points = np.asarray(template_pcd.points)
    source_points = np.asarray(source_pcd.points)

    # Resample to the number of points the model expects
    template_resampled = resample_point_cloud(template_points, args.num_points)
    source_resampled = resample_point_cloud(source_points, args.num_points)

    # Convert to torch tensors
    template_tensor = torch.from_numpy(template_resampled).float()
    source_tensor = torch.from_numpy(source_resampled).float()

    return template_tensor, source_tensor

def test(args, model, data):
    """Runs the registration test."""
    model.eval()
    template, source = data

    # Add a batch dimension
    template = template.view(1, -1, 3)
    source = source.view(1, -1, 3)

    template = template.to(args.device)
    source = source.to(args.device)

    # Run the model
    result = model(template, source, maxiter=args.max_iter)
    est_T = result['est_T']

    # Visualize the result
    visualize_result(template.detach().cpu().numpy(), source.detach().cpu().numpy(), est_T.detach().cpu().numpy())

def options():
    """Defines command-line options."""
    parser = argparse.ArgumentParser(description='Point Cloud Registration using PointNetLK with PCD files')

    # Input data settings
    parser.add_argument('--template_path', type=str, required=True,
                        help='Path to the template .pcd file')
    parser.add_argument('--source_path', type=str, required=True,
                        help='Path to the source .pcd file')
    parser.add_argument('--num_points', default=8192, type=int,
                        metavar='N', help='Number of points to resample to (default: 1024)')

    # Model settings
    parser.add_argument('--pretrained', default='pretrained/best_model.t7', type=str,
                        metavar='PATH', help='Path to pretrained model file (default: pretrained/best_model.t7)')
    parser.add_argument('--emb_dims', default=1024, type=int,
                        metavar='K', help='Dimension of the feature vector (default: 1024)')
    parser.add_argument('--symfn', default='max', choices=['max', 'avg'],
                        help='Symmetric function (default: max)')
    parser.add_argument('--max_iter', default=10, type=int,
                        metavar='N', help='Maximum iterations for LK algorithm (default: 10)')
    
    # System settings
    parser.add_argument('--device', default='cuda:0', type=str,
                        metavar='DEVICE', help='Use CUDA if available (e.g., "cuda:0" or "cpu")')

    args = parser.parse_args()
    return args

def main():
    args = options()

    torch.backends.cudnn.deterministic = True

    if not torch.cuda.is_available():
        args.device = 'cpu'
    args.device = torch.device(args.device)

    # Create PointNetLK Model
    ptnet = PointNet_features(emb_dims=args.emb_dims, symfn=args.symfn)
    model = PointLK(ptnet=ptnet)

    if args.pretrained:
        if not os.path.isfile(args.pretrained):
            print(f"Error: Pretrained model not found at {args.pretrained}")
            sys.exit(1)
        model.load_state_dict(torch.load(args.pretrained, map_location='cpu'))
    
    model.to(args.device)

    # Load data from PCD files
    pcd_data = read_data_from_pcd(args)
    
    # Run the test
    test(args, model, pcd_data)

if __name__ == '__main__':
    main()
