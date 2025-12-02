#define _CRT_SECURE_NO_WARNINGS

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* Mandelbrot calculation for a single point */
int mandelbrot(double real, double imag, int max_iter) {
    double z_real = 0.0;
    double z_imag = 0.0;
    int iter = 0;

    while (z_real * z_real + z_imag * z_imag <= 4.0 && iter < max_iter) {
        double temp = z_real * z_real - z_imag * z_imag + real;
        z_imag = 2 * z_real * z_imag + imag;
        z_real = temp;
        iter++;
    }
    return iter;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    double start_time = MPI_Wtime();


    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Mandelbrot parameters
    int width = 800;
    int height = 800;
    int max_iter = 1000;
    double x_min = -2.0, x_max = 1.0;
    double y_min = -1.5, y_max = 1.5;

    // Calculate rows per process (static scheduling)
    int rows_per_proc = height / size;
    int start_row = rank * rows_per_proc;
    int end_row = (rank == size - 1) ? (height - 1) : (start_row + rows_per_proc - 1);

    // Allocate memory for local result
    int* local_result = (int*)malloc((end_row - start_row + 1) * width * sizeof(int));

    // Compute Mandelbrot for assigned rows
    for (int i = start_row; i <= end_row; i++) {
        for (int j = 0; j < width; j++) {
            double real = x_min + j * (x_max - x_min) / width;
            double imag = y_min + i * (y_max - y_min) / height;
            local_result[(i - start_row) * width + j] = mandelbrot(real, imag, max_iter);
        }
    }

    // Gather all results at rank 0
    int* full_result = NULL;
    if (rank == 0) {
        full_result = (int*)malloc(width * height * sizeof(int));

    }

    // Count of elements per process
    int* counts = (int*)malloc(size * sizeof(int));
    int* displs = (int*)malloc(size * sizeof(int));
    for (int i = 0; i < size; i++) {
        int start = i * rows_per_proc;
        int end = (i == size - 1) ? (height - 1) : (start + rows_per_proc - 1);
        counts[i] = (end - start + 1) * width;
        displs[i] = start * width;
    }

    MPI_Gatherv(local_result, (end_row - start_row + 1) * width, MPI_INT,
        full_result, counts, displs, MPI_INT,
        0, MPI_COMM_WORLD);


    // Rank 0 can write to file or just confirm
    if (rank == 0) {
        FILE* f = fopen("mandelbrot_static.ppm", "w");
        fprintf(f, "P3\n%d %d\n255\n", width, height);

        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                int val = full_result[i * width + j];
                int color = (int)(255.0 * val / max_iter);
                fprintf(f, "%d %d %d ", color, color, color); // grayscale
            }
            fprintf(f, "\n");
        }
        fclose(f);

        printf("Mandelbrot computed successfully!\n");
        // Optionally write to a file here
    }

    free(local_result);
    if (rank == 0) free(full_result);
    free(counts);
    free(displs);
    double end_time = MPI_Wtime();
    if (rank == 0) {
        printf("Execution time with %d processes = %f seconds\n", size, end_time - start_time);
    }

    MPI_Finalize();
    return 0;

}
