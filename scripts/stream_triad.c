// STREAM-style triad a[i]=b[i]+s*c[i]; 3 arrays x 80M doubles (1.9 GB), best of 10
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#define N 80000000L
int main(){
  double *a=malloc(N*8),*b=malloc(N*8),*c=malloc(N*8); double s=3.0, best=1e9;
  #pragma omp parallel for
  for(long i=0;i<N;i++){a[i]=0;b[i]=1;c[i]=2;}
  for(int k=0;k<10;k++){
    double t=omp_get_wtime();
    #pragma omp parallel for
    for(long i=0;i<N;i++) a[i]=b[i]+s*c[i];
    t=omp_get_wtime()-t; if(t<best)best=t;
  }
  printf("threads=%d triad=%.1f GB/s (check %.0f)\n",omp_get_max_threads(),3.0*N*8/best/1e9,a[N/2]);
  return 0;
}
