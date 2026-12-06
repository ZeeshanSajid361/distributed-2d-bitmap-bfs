// Minimal mpiP-style PMPI interposer: time spent in each MPI call, per rank.
#include <mpi.h>
#include <stdio.h>
static double t_ar_bmp, t_ar_par, t_ar_other, t_bar, t_bc, t_agv, t_inbfs, t0bfs; static long n_ar;
int MPI_Allreduce(const void *s, void *r, int c, MPI_Datatype d, MPI_Op o, MPI_Comm cm){
  double t=PMPI_Wtime(); int e=PMPI_Allreduce(s,r,c,d,o,cm); t=PMPI_Wtime()-t; n_ar++;
  if(d==MPI_UINT64_T) t_ar_bmp+=t; else if(d==MPI_INT && o==MPI_MAX && cm==MPI_COMM_WORLD) t_ar_par+=t; else t_ar_other+=t; return e;}
int MPI_Barrier(MPI_Comm c){double t=PMPI_Wtime();int e=PMPI_Barrier(c);t_bar+=PMPI_Wtime()-t;t0bfs=PMPI_Wtime();return e;}
int MPI_Bcast(void*b,int c,MPI_Datatype d,int r,MPI_Comm cm){double t=PMPI_Wtime();int e=PMPI_Bcast(b,c,d,r,cm);t_bc+=PMPI_Wtime()-t;return e;}
int MPI_Allgatherv(const void*s,int sc,MPI_Datatype sd,void*r,const int*rc,const int*dp,MPI_Datatype rd,MPI_Comm cm){double t=PMPI_Wtime();int e=PMPI_Allgatherv(s,sc,sd,r,rc,dp,rd,cm);t_agv+=PMPI_Wtime()-t;return e;}
int MPI_Finalize(void){int r;PMPI_Comm_rank(MPI_COMM_WORLD,&r);
  double v[4]={t_ar_bmp,t_ar_par,t_agv+t_ar_other,(double)n_ar},mx[4];
  PMPI_Reduce(v,mx,4,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
  if(r==0) fprintf(stderr,"PMPI(max over ranks, s): Allreduce next_bmp(BOR)=%.3f  Allreduce parent_cand(MAX,n ints)=%.3f  final gather=%.3f  calls=%.0f\n",mx[0],mx[1],mx[2],mx[3]);
  return PMPI_Finalize();}
