/*Coding Assignment : All the inputs are read from the file*/
#include<bits/stdc++.h>
#define rep(i,a,b)   for(int i=a;i<=b;i++)
#define square(x)   (x)*(x)
#define eta 0.3
#define alpha 0.2
#define ERROR 0.002
using namespace std;

double randno(){
    constexpr int FLOAT_MIN = -1;
    constexpr int FLOAT_MAX = 1;
    return FLOAT_MIN + (float)(rand()) / ((float)(RAND_MAX/(FLOAT_MAX - FLOAT_MIN)));
}

double logSigmoid(double x){
    return 1/(1+exp(-x));
}



int main()
{
    freopen("concreteStrength.txt","r",stdin);
    freopen("output.txt","w",stdout);
    int L;/*No of input neuron*/
    int M;/*No of hidden neuron*/
    int N;/*No of output neuron*/
    int P;/*No of training pattern*/;
    cin>>L>>M>>N>>P;
    int t_P;
   // cin>>t_P;

    /*Taking input [I] and training output [TO] from user*/
    double I[L][P],TO[N][P];
    rep(p,0,P-1){
        int ii;
        cin>>ii;
        rep(i,0,L-1){
            cin>>I[i][p];
        }
        rep(k,0,N-1){
            cin>>TO[k][p];
        }
    }
    
    

    //Normalisation of input
    vector<double> min_input(L,INT_MAX),max_input(L,INT_MIN);
    rep(i,0,L-1){
        rep(p,0,P-1){
            min_input[i]=min(min_input[i],I[i][p]);
            max_input[i]=max(max_input[i],I[i][p]);
        }
        rep(p,0,P-1){
            I[i][p] = 0.1 + (0.8*((I[i][p] - min_input[i])/(max_input[i] - min_input[i])));
        }
    }
    //Normalisation of training output
    vector<double> min_output(N,INT_MAX),max_output(N,INT_MIN);
    rep(k,0,N-1){
        rep(p,0,P-1){
            min_output[k]=min(min_output[k],TO[k][p]);
            max_output[k]=max(max_output[k],TO[k][p]);
        }
        rep(p,0,P-1){
            TO[k][p] = 0.1 + (0.8*((TO[k][p] - min_output[k])/(max_output[k] - min_output[k])));
        }
    }

    /*Randomly initialising [V] and [W]*/
    double V[L+1][M],W[M+1][N];
    double old_delta_V[L+1][M]={ };
    double old_delta_W[M+1][N]={ };
    srand(time(nullptr));
    rep(i,0,L){
        rep(j,0,M-1){
            V[i][j]=randno();
        }
    }
    rep(i,0,M){
        rep(j,0,N-1){
            W[i][j]=randno();
        }
    }

    double mse=DBL_MAX;
    int it=0;
    while(it<=100000){
        it++;
        //Calculating input and output of hidden layer
        double IH[M][P],OH[M][P];
        rep(p,0,P-1){
            rep(j,0,M-1){
                IH[j][p]=V[0][j];
                rep(i,1,L){
                    IH[j][p]+=I[i-1][p]*V[i][j];
                }
                OH[j][p]=logSigmoid(IH[j][p]);
            }
        }
        /*Calculating input and output of output layer*/
        double IO[N][P],OO[N][P];
        rep(p,0,P-1){
            rep(k,0,N-1){
                IO[k][p]=W[0][k];
                rep(j,1,M){
                    IO[k][p]+=OH[j-1][p]*W[j][k];
                }
                OO[k][p]=logSigmoid(IO[k][p]);
            }
        }

        /*Calculating error and MSE*/
        double error[P]={ };
        mse=0;
        rep(p,0,P-1){
            rep(k,0,N-1){
                error[p]+=square(TO[k][p]-OO[k][p]);
            }
            error[p]/=2;
            mse+=error[p];
        }
        mse/=P;
        cout<<it<<"\t "<<mse<<"\n";

        //Calculating [delta_V]
        double delta_V[L+1][M]={ };
        rep(i,0,L){
            rep(j,0,M-1){
                rep(p,0,P-1){
                    rep(k,0,N-1){
                        if(i==0){
                            delta_V[i][j]+=(eta/(N*P))*(TO[k][p]-OO[k][p])*OO[k][p]*(1-OO[k][p])*W[j+1][k]*OH[j][p]*(1-OH[j][p])*1;
                        }
                        else{
                            delta_V[i][j]+=(eta/(N*P))*(TO[k][p]-OO[k][p])*OO[k][p]*(1-OO[k][p])*W[j+1][k]*OH[j][p]*(1-OH[j][p])*I[i-1][p];
                        }
                    }
                }
            }
        }
        //Calculating [delta_W]
        double delta_W[M+1][N]={ };
        rep(j,0,M){
            rep(k,0,N-1){
                rep(p,0,P-1){
                    if(j==0){
                         delta_W[j][k]+=(eta/P)*(TO[k][p]-OO[k][p])*OO[k][p]*(1-OO[k][p]);
                    }
                    else{
                         delta_W[j][k]+=(eta/P)*(TO[k][p]-OO[k][p])*OO[k][p]*(1-OO[k][p])*OH[j-1][p];
                    }
                   
                }
            }
        }

        
        //[V]=[V]+[Delta_V]
        rep(i,0,L){
            rep(j,0,M-1){
                delta_V[i][j]+=(alpha*old_delta_V[i][j]);
                V[i][j]+=delta_V[i][j];
            }
        }
        rep(i,0,L){
            rep(j,0,M-1){
                old_delta_V[i][j]=delta_V[i][j];
            }
        }

        
        //[W]=[W]+[Delta_W]
        rep(j,1,M){
            rep(k,0,N-1){
                delta_W[j][k]+=(alpha*old_delta_W[j][k]);
                W[j][k]+=delta_W[j][k];
            }
        }
        rep(j,1,M){
            rep(k,0,N-1){
                old_delta_W[j][k]=delta_W[j][k];
            }
        }


       
    }

    cout<<"1)The Mean Square Error after "<<it<<" number of iterations is "<<mse<<".\n\n";
    cout<<"2)The Output of the network is as follows:\n\n";
    cout<<"Pattern Number\tOutput\n";
}
    

//     /*Testing of ANN*/
    
//     P=t_P;
//     double t_I[L][t_P],t_TO[N][t_P];
//     rep(p,0,t_P-1){
//         rep(i,0,L-1){
//             cin>>t_I[i][p];
//         }
        
//         rep(k,0,N-1){
//             cin>>t_TO[k][p];
//         }
        
//     }


//     //Normalisation of training input
//     vector<double> t_min_input(L,INT_MAX),t_max_input(L,INT_MIN);
//     rep(i,0,L-1){
//         rep(p,0,t_P-1){
//             t_min_input[i]=min(t_min_input[i],t_I[i][p]);
//             t_max_input[i]=max(t_max_input[i],t_I[i][p]);
//         }
//         rep(p,0,t_P-1){
//             t_I[i][p] = 0.1 + (0.8*((t_I[i][p] - t_min_input[i])/(t_max_input[i] - t_min_input[i])));
//         }
//     }
//     //Normalisation of training output
//     vector<double> t_min_output(N,INT_MAX),t_max_output(N,INT_MIN);
//     rep(k,0,N-1){
//         rep(p,0,t_P-1){
//             t_min_output[k]=min(t_min_output[k],t_TO[k][p]);
//             t_max_output[k]=max(t_max_output[k],t_TO[k][p]);
//         }
//         rep(p,0,t_P-1){
//             t_TO[k][p] = 0.1 + (0.8*((t_TO[k][p] - t_min_output[k])/(t_max_output[k] - t_min_output[k])));
//         }
//     }

//     double IH[M][P],OH[M][P];
//     rep(p,0,P-1){
//         rep(j,0,M-1){
//             IH[j][p]=V[0][j];
//             rep(i,1,L){
//                 IH[j][p]+=t_I[i-1][p]*V[i][j];
//             }
//             OH[j][p]=logSigmoid(IH[j][p]);
//         }
//     }
//     /*Calculating input and output of output layer*/
//     double IO[N][P],OO[N][P];
//     rep(p,0,P-1){
//         rep(k,0,N-1){
//             IO[k][p]=W[0][k];
//             rep(j,1,M){
//                 IO[k][p]+=OH[j-1][p]*W[j][k];
//             }
//             OO[k][p]=logSigmoid(IO[k][p]);
            
//         }
//     }

//     /*Calculating error and MSE in prediction*/
//     double error[P]={ };
//     double mse_p=0;
//     rep(p,0,P-1){
//         cout<<p+1<<"\t\t";
//         rep(k,0,N-1){
//             error[p]+=square(t_TO[k][p]-OO[k][p]);
//             /*Denormalising the output*/
//             OO[k][p] = t_min_output[k] + ((OO[k][p] - 0.1)*(t_max_output[k] - t_min_output[k])/0.8);
//             cout<<OO[k][p]<<"\t";
//         }
//         cout<<endl;
//         error[p]/=2;
//         mse_p+=error[p];
//     }
//     mse_p/=P;
   
//     cout<<endl<<"3)The Mean Square Error in prediction is "<<mse_p<<".\n";
        

//     return 0;
// }