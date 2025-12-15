import matplotlib.pyplot as plt

# Set the global default font size to 12
plt.rcParams.update({'font.size': 12})

def plot_results(illuminations, face_counts, confidences):
    """Results visualization."""
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot: illumination vs faces quantity
    ax1.scatter(illuminations, face_counts, alpha=0.6, label='Faces quantity')
    ax1.set_xlabel('Illumination (mean pixel value)')
    ax1.set_ylabel('Quantity of detected faces', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    
    # Second axis: illumination vs confidence
    ax2 = ax1.twinx()
    ax2.scatter(illuminations, confidences, alpha=0.6, color='orange', label='Mean confidence')
    ax2.set_ylabel('Mean confidence of detection', color='orange')
    ax2.tick_params(axis='y', labelcolor='orange')
    
    # Title is not necessary for IEEE paper
    # plt.title('Dependency of face detection from illumination')
    fig.legend(loc='upper left')
    plt.savefig("results_plot.png", dpi=300)
