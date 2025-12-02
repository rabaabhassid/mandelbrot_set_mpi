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

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Mandelbrot parameters
    int width = 800, height = 800, max_iter = 1000;
    double x_min = -2.0, x_max = 1.0;
    double y_min = -1.5, y_max = 1.5;

    int* full_result = NULL;
    if (rank == 0) full_result = (int*)malloc(width * height * sizeof(int));

    int next_row = 0;
    MPI_Status status;

    if (rank == 0) { // Master
        int active_workers = size - 1;
        while (active_workers > 0) {
            int row_index;
            MPI_Recv(&row_index, 1, MPI_INT, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, &status);
            int worker = status.MPI_SOURCE;

            if (row_index < height) {
                int* row_data = (int*)malloc(width * sizeof(int));
                for (int j = 0; j < width; j++) {
                    double real = x_min + j * (x_max - x_min) / width;
                    double imag = y_min + row_index * (y_max - y_min) / height;
                    row_data[j] = mandelbrot(real, imag, max_iter);
                }
                MPI_Send(row_data, width, MPI_INT, worker, 1, MPI_COMM_WORLD);
                free(row_data);
                next_row++;
            }
            else {
                int dummy = -1;
                MPI_Send(&dummy, 1, MPI_INT, worker, 1, MPI_COMM_WORLD);
                active_workers--;
            }
        }
    }
    else { // Worker
        while (1) {
            MPI_Send(&next_row, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);
            int* row_data = (int*)malloc(width * sizeof(int));
            MPI_Recv(row_data, width, MPI_INT, 0, 1, MPI_COMM_WORLD, &status);

            if (row_data[0] == -1) {
                free(row_data);
                break;
            }
            int row_index = next_row++;
            for (int j = 0; j < width; j++) {
                full_result[row_index * width + j] = row_data[j];
            }
            free(row_data);
        }
    }

    // Rank 0 writes output image
    if (rank == 0) {
        FILE* f;
        fopen_s(&f, "mandelbrot_dynamic.ppm", "w");
        fprintf(f, "P3\n%d %d\n255\n", width, height);
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                int color = (int)(255.0 * full_result[i * width + j] / max_iter);
                fprintf(f, "%d %d %d ", color, color, color);
            }
            fprintf(f, "\n");
        }
        fclose(f);
        printf("Dynamic Mandelbrot image saved as mandelbrot_dynamic.ppm\n");
        free(full_result);
    }

    MPI_Finalize();
    return 0;
}
